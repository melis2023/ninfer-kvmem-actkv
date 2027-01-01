#include "serve/generation_service.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <filesystem>
#include <fstream>

#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

// --config files under the command line (product/option_layers.h), and the router's view of them.
int launch_configuration_tests() {
    int failures         = 0;
    const auto directory = std::filesystem::temp_directory_path() / "ninfer_serve_config_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const auto write = [&](const char* name, const char* text) {
        const auto path = directory / name;
        std::ofstream(path) << text;
        return path.string();
    };
    const auto half = write("fp16.json", R"({"model":"model.ninfer","kv-dtype":"fp16"})");
    failures +=
        check(parse({"ninfer-serve", "--config", half}).kv_cache == ninfer::KvCacheStorage::Float16,
              "flat serving JSON did not preserve native FP16 selection");
    failures += check(!parse({"ninfer-serve", "--config", half}).kv_cache_automatic,
                      "a configured kv-dtype left the storage to the Engine");
    {
        const auto mxfp8 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "mxfp8"});
        failures += check(mxfp8.kv_cache == ninfer::KvCacheStorage::Mxfp8 && !mxfp8.kv_cache_automatic,
                          "--kv-dtype mxfp8 did not select MXFP8 KV explicitly");
        failures += check(parse({"ninfer-serve", "model.ninfer"}).kv_cache_automatic,
                          "serving without --kv-dtype did not leave the storage to the Engine");
    }
    const std::string base = write("base.ini", "model = from-file.ninfer\n"
                                               "host = 0.0.0.0\n"
                                               "port = 9000\n"
                                               "api-key = do-not-log\n"
                                               "admin-token = stop-secret\n"
                                               "max-context = 32768\n"
                                               "spec = mtp\n"
                                               "draft-tokens = 4\n"
                                               "adaptive-mtp = true\n"
                                               "device-profile = off\n"
                                               "models-max = 2\n");
    const auto layered =
        parse({"ninfer-serve", "--config", base, "--port", "9100", "--spec", "none"});
    failures += check(layered.artifact_path == "from-file.ninfer" && layered.host == "0.0.0.0" &&
                          layered.port == 9100 && layered.max_context == 32768 &&
                          layered.api_key == "do-not-log" &&
                          layered.admin_token == "stop-secret" &&
                          layered.device_profile == "off",
                      "a configuration file's options and artifact did not reach the server");
    {
        // A launch configuration file may explicitly set --max-pending-requests 0; it must
        // survive config loading as an explicit zero (distinct from the omitted default), not be
        // dropped or replaced by the default.
        const auto zero_config = write("zero.ini",
                                       "model = from-file.ninfer\n"
                                       "max-concurrency = 4\n"
                                       "max-pending-requests = 0\n");
        const auto zero = parse({"ninfer-serve", "--config", zero_config});
        failures += check(zero.max_pending_requests == 0 && zero.max_pending_requests_given &&
                              zero.max_concurrency == 4,
                          "a config file's explicit --max-pending-requests 0 did not survive");
    }
    failures += check(layered.speculative.backend == ninfer::SpeculativeBackend::None &&
                          layered.speculative.draft_tokens == 0 &&
                          layered.speculative.mtp_policy == ninfer::MtpDraftPolicy::Fixed,
                      "--spec none must take the file's draft settings away");
    bool secret_logged = false;
    bool redacted      = false;
    for (const std::string& argument : layered.effective_arguments) {
        secret_logged = secret_logged || argument == "do-not-log" || argument == "stop-secret";
        redacted      = redacted || argument == "<redacted>";
    }
    failures += check(!secret_logged && redacted,
                      "the merged arguments must carry the API key and admin token redacted");
    failures += check(layered.model_layers.size() == 2 &&
                          layered.model_layers[0].source == base &&
                          layered.model_layers[1].source == "command line",
                      "each layer must reach a router's models");
    bool router_option_kept = false;
    for (const auto& layer : layered.model_layers) {
        for (const std::string& argument : layer.arguments) {
            router_option_kept = router_option_kept || argument == "--models-max";
        }
    }
    failures += check(!router_option_kept, "a router option reached the models' layers");

    // The router parses each model's catalog layers the same way.
    const auto model = parse_serve_options(ninfer::product::CommandLine{
        .program   = "ninfer-serve",
        .artifact  = "small.ninfer",
        .layers    = {{.source = "preset [*]", .arguments = {"--max-context", "4096"}},
                      {.source = "preset [small]", .arguments = {"--no-cuda-graph"}},
                      {.source = "command line", .arguments = {"--max-context", "8192"}}}});
    failures += check(model.artifact_path == "small.ninfer" && model.max_context == 8192 &&
                          model.cuda_graph_mode == ninfer::CudaGraphMode::Off,
                      "a router model's layers were not merged in order");

    const std::string contradictory = write("contradictory.ini", "spec = none\ndraft-tokens = 4\n");
    bool contradiction_rejected     = false;
    try {
        (void)parse({"ninfer-serve", "m.ninfer", "--config", contradictory});
    } catch (const std::invalid_argument&) { contradiction_rejected = true; }
    failures += check(contradiction_rejected, "one file's contradictory options were accepted");
    std::filesystem::remove_all(directory);

    // Every launch configuration the repository ships parses as ninfer-serve options.
    std::size_t shipped = 0;
    for (const auto& entry : std::filesystem::directory_iterator(
             std::filesystem::path(NINFER_SOURCE_DIR) / "configs")) {
        if (entry.path().extension() != ".ini") { continue; }
        ++shipped;
        try {
            const auto options = parse({"ninfer-serve", "--config", entry.path().string()});
            failures += check(!options.artifact_path.empty(),
                              "a shipped configuration names no model");
        } catch (const std::exception& error) {
            std::cerr << entry.path().string() << ": " << error.what() << '\n';
            ++failures;
        }
    }
    failures += check(shipped > 0, "no shipped launch configurations found");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).speculative.draft_min_p,
                      "draft confidence must be opt-in");
    // Without --spec the floor is kept for the MTP the Engine chooses, zero included.
    for (const auto* floor : {"0", "0.3"}) {
        const auto automatic = parse({"ninfer-serve", "model.ninfer", "--draft-min-p", floor});
        failures += check(automatic.speculative.automatic &&
                              automatic.speculative.draft_min_p == std::stof(floor),
                          "server did not keep draft confidence for automatic speculation");
    }
    for (const auto* backend : {"mtp", "dflash2"}) {
        for (const auto* floor : {"0", "0.3", "1"}) {
            failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", backend,
                                    "--draft-tokens", "4", "--draft-min-p", floor})
                                  .speculative.draft_min_p == std::stof(floor),
                              "server did not preserve draft confidence");
        }
    }
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-min-p", "-0.1"},
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-min-p", "1.1"},
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-min-p", "nan"},
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-min-p", "inf"},
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-min-p", "0.3x"},
             {"--spec", "dflash", "--draft-tokens", "4", "--draft-min-p", "0.3"},
             {"--spec", "none", "--draft-min-p", "0.3"}}) {
        std::vector<std::string> full{"ninfer-serve", "model.ninfer"};
        full.insert(full.end(), args.begin(), args.end());
        bool rejected = false;
        try { (void)parse(full); } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted invalid draft confidence");
    }
    // The prefill stall budget: off unless set, at most a minute.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).prefill_stall_budget_ms == 0 &&
                          parse({"ninfer-serve", "model.ninfer", "--prefill-stall-budget-ms", "250"})
                                  .prefill_stall_budget_ms == 250,
                      "--prefill-stall-budget-ms is off by default and keeps its value");
    for (const char* value : {"60001", "-1", "x"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-stall-budget-ms", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --prefill-stall-budget-ms was accepted");
    }
    // The peer-prefill span cap: off by default, at most the eight chunks of a span.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).peer_prefill_span_chunks == 0 &&
                          parse({"ninfer-serve", "model.ninfer", "--peer-prefill-span-chunks", "2"})
                                  .peer_prefill_span_chunks == 2,
                      "--peer-prefill-span-chunks is off by default and keeps its value");
    for (const char* value : {"9", "-1", "x"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--peer-prefill-span-chunks", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --peer-prefill-span-chunks was accepted");
    }
    // The drafter's kept experts: the Engine's default unless set, DSpark only.
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).speculative.draft_experts,
                      "--draft-experts must default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-experts",
                             "32"}).speculative.draft_experts == 32U,
                      "server did not preserve --draft-experts");
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-experts", "64"},
             {"--draft-experts", "64"}}) {
        std::vector<std::string> full{"ninfer-serve", "model.ninfer"};
        full.insert(full.end(), args.begin(), args.end());
        bool rejected = false;
        try {
            (void)parse(full);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --draft-experts was accepted");
    }
    // DSpark's confidence floor: the drafter's default unless set, 0..1, DSpark only.
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).speculative.draft_confidence,
                      "DSpark's floor must default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-confidence",
                             "0"}).speculative.draft_confidence == 0.0F,
                      "server did not preserve --draft-confidence");
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"--spec", "dspark", "--draft-confidence", "1.5"},
             {"--spec", "mtp", "--draft-tokens", "4", "--draft-confidence", "0.5"},
             {"--draft-confidence", "0.5"}}) {
        std::vector<std::string> full{"ninfer-serve", "model.ninfer"};
        full.insert(full.end(), args.begin(), args.end());
        bool rejected = false;
        try { (void)parse(full); } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid --draft-confidence");
    }
    {
        // Inkling 2's DSpark drafter takes the floor of its drafts' probabilities.
        const auto spark = parse({"ninfer-serve", "model.ninfer", "--spec", "dspark",
                                  "--draft-tokens", "2", "--draft-min-p", "0.3"}).speculative;
        failures += check(spark.backend == ninfer::SpeculativeBackend::DSpark &&
                              spark.draft_tokens == 2 && spark.draft_min_p == 0.3F,
                          "server did not preserve --spec dspark --draft-min-p");
    }
    {
        const auto dmtp = parse({"ninfer-serve", "model.ninfer", "--draft-model", "d.ninfer",
                                 "--spec", "dmtp"}).speculative;
        failures += check(dmtp.backend == ninfer::SpeculativeBackend::DMtp &&
                              dmtp.draft_tokens == 7 && dmtp.draft_model == "d.ninfer" &&
                              dmtp.ngram_draft_tokens == 0,
                          "DMTP must propose one MTP token and six masked tokens by default");
        const auto spine = parse({"ninfer-serve", "model.ninfer", "--spec", "dspine",
                                  "--draft-model", "drafter.ninfer", "--draft-tokens", "7",
                                  "--draft-min-p", "0.3"}).speculative;
        failures += check(spine.backend == ninfer::SpeculativeBackend::DSpine &&
                              spine.draft_model == "drafter.ninfer" && spine.draft_tokens == 7 &&
                              spine.draft_min_p == 0.3F && spine.ngram_draft_tokens == 0,
                          "server did not preserve --spec dspine");
        for (const auto& args : std::vector<std::vector<std::string>>{
                 {"--spec", "dmtp"},
                 {"--spec", "dmtp", "--draft-model", "d.ninfer", "--draft-tokens", "1"},
                 {"--spec", "dmtp", "--draft-model", "d.ninfer", "--draft-tokens", "8"},
                 {"--spec", "dspine", "--draft-tokens", "7"},
                 {"--spec", "dspine", "--draft-model", "d.ninfer"},
                 {"--spec", "dspine", "--draft-model", "d.ninfer", "--draft-tokens", "16"},
                 {"--spec", "mtp", "--draft-tokens", "4", "--draft-model", "d.ninfer"},
                 {"--draft-model", "d.ninfer"}}) {
            std::vector<std::string> full{"ninfer-serve", "model.ninfer"};
            full.insert(full.end(), args.begin(), args.end());
            bool rejected = false;
            try { (void)parse(full); } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "server accepted --draft-model or --spec dspine out of "
                                        "their contract");
        }
    }
    {
        failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                 "--draft-tree", "31", "--lookup-ngram", "8",
                                 "--lookup-draft-tokens", "127"}).speculative.draft_tree == 31, "server lost tree");
        const auto fixed = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                  "--no-draft-probes", "--draft-gemv-order",
                                  "--draft-min-joint-p", "0.2"}).speculative;
        failures += check(fixed.draft_min_joint_p == 0.2F, "server lost joint floor");
        failures += check(!fixed.draft_probes, "server lost --no-draft-probes");
        failures += check(fixed.draft_gemv_order, "server lost --draft-gemv-order");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                 "--batch-draft-tokens", "4,3,0"}).speculative.batch_draft_tokens ==
                              std::vector<std::uint32_t>{4, 3, 0},
                          "server lost --batch-draft-tokens");
        // A context lookup's rounds take a width of their own; --draft-tokens is a drafter's.
        const auto lookup = parse({"ninfer-serve", "model.ninfer", "--lookup-ngram", "4",
                                   "--lookup-draft-tokens", "127"}).speculative;
        failures += check(lookup.backend == ninfer::SpeculativeBackend::None &&
                              lookup.lookup_ngram == 4 && lookup.lookup_draft_tokens == 127 &&
                              lookup.draft_tokens == 0,
                          "server refused or lost a context lookup's --lookup-draft-tokens");
        for (const std::vector<std::string>& args :
             {std::vector<std::string>{"--draft-tokens", "5"},
              std::vector<std::string>{"--lookup-ngram", "4", "--draft-tokens", "5"},
              std::vector<std::string>{"--spec", "dflash2", "--adaptive-mtp", "--no-draft-probes"},
              std::vector<std::string>{"--spec", "mtp", "--no-draft-probes"},
              std::vector<std::string>{"--spec", "mtp", "--draft-gemv-order"},
              std::vector<std::string>{"--spec", "dflash2", "--adaptive-mtp", "--draft-gemv-order"},
              std::vector<std::string>{"--spec", "mtp", "--draft-tree", "15"},
              std::vector<std::string>{"--spec", "mtp", "--batch-draft-tokens", "3"},
              std::vector<std::string>{"--spec", "dflash2", "--batch-draft-tokens", "16"},
              std::vector<std::string>{"--spec", "dflash2", "--batch-draft-tokens", "3,"},
              std::vector<std::string>{"--spec", "dflash2", "--batch-draft-tokens", "-1"},
              std::vector<std::string>{"--spec", "dflash2", "--draft-tree", "15", "--draft-min-p", "0.5"},
              std::vector<std::string>{"--spec", "dflash2", "--draft-min-p", "0.4",
                                       "--draft-min-joint-p", "0.2"},
              std::vector<std::string>{"--spec", "mtp", "--draft-min-joint-p", "0.2"},
              std::vector<std::string>{"--spec", "dflash2", "--draft-min-joint-p", "1.1"},
              std::vector<std::string>{"--lookup-draft-tokens", "5"},
              std::vector<std::string>{"--lookup-ngram", "4", "--lookup-draft-tokens", "128"}}) {
            std::vector<std::string> full{"ninfer-serve", "model.ninfer"};
            full.insert(full.end(), args.begin(), args.end());
            bool rejected = false;
            try { (void)parse(full); } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "server accepted --draft-tokens without --spec, "
                                        "--lookup-draft-tokens without --lookup-ngram or a lookup "
                                        "width past 127");
        }
    }
    failures += check(parse({"ninfer-serve", "model.ninfer"}).embedding_residency ==
                              ninfer::EmbeddingResidency::Auto &&
                          parse({"ninfer-serve", "model.ninfer", "--embedding-residency", "host"})
                                  .embedding_residency == ninfer::EmbeddingResidency::Host &&
                          parse({"ninfer-serve", "model.ninfer", "--embedding-residency",
                                 "device"})
                                  .embedding_residency == ninfer::EmbeddingResidency::Device,
                      "server did not default the embedding to auto or keep a chosen residency");
    {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--embedding-residency", "ram"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid embedding residency");
    }
    {
        const ninfer::KvHostTier off = parse({"ninfer-serve", "model.ninfer"}).kv_host_tier;
        const ninfer::KvHostTier mib =
            parse({"ninfer-serve", "model.ninfer", "--kv-host-mib", "6144"}).kv_host_tier;
        const ninfer::KvHostTier automatic =
            parse({"ninfer-serve", "model.ninfer", "--kv-host-mib", "auto"}).kv_host_tier;
        failures += check(!off.enabled() && mib.enabled() && !mib.automatic &&
                              mib.bytes == (6144ULL << 20) && automatic.enabled() &&
                              automatic.automatic && automatic.bytes == 0,
                          "server did not default the KV host tier off or keep --kv-host-mib");
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--kv-host-mib", "lots"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid --kv-host-mib");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer", "--expert-residency", "host"})
                               .hybrid_experts.dma_share.has_value(),
                      "server must default the expert DMA share to automatic");
    {
        using Format = ninfer::QsaIndexerDtype;
        failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer"}))
                                  .qsa_indexer_dtype == Format::Fp32,
                          "the QSA index must default to FP32");
        for (const auto& [name, format] :
             {std::pair{"fp32", Format::Fp32}, std::pair{"bf16", Format::Bf16},
              std::pair{"int8", Format::Int8}, std::pair{"fp8_e4m3", Format::Fp8E4m3}}) {
            const auto options = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "int8",
                                        "--qsa-indexer-dtype", name});
            failures += check(make_engine_options(options).qsa_indexer_dtype == format,
                              "the selected QSA key format did not reach the engine");
        }
        bool rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--qsa-indexer-dtype", "fp8"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "the server accepted an ambiguous QSA key format");
    }
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).kv_resident_positions &&
                          parse({"ninfer-serve", "model.ninfer", "--kv-resident", "8192"})
                                  .kv_resident_positions == 8192U &&
                          parse({"ninfer-serve", "model.ninfer", "--kv-resident", "all"})
                                  .kv_resident_positions == 0U,
                      "server did not preserve --kv-resident");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--kv-page-budget", "150"}).kv_page_budget_mib ==
                150 &&
            parse({"ninfer-serve", "model.ninfer"}).kv_page_budget_mib == 0,
        "Inkling KV pages must be opt-in");
    for (const auto* value : {"0", "nan", "auto1"}) {
        bool rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--kv-resident", value}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid --kv-resident");
    }
    // --loop-kv: per-pass (lossless) by default, each lossy mode reaching the Engine.
    failures += check(make_engine_options(parse({"ninfer-serve", "model.ninfer"})).loop_kv ==
                              ninfer::LoopKvCache::PerPass &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--loop-kv",
                                                     "last-full"}))
                                  .loop_kv == ninfer::LoopKvCache::LastFull &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--loop-kv",
                                                     "last-all"}))
                                  .loop_kv == ninfer::LoopKvCache::LastAll,
                      "server did not carry --loop-kv to the Engine options");
    for (const auto* value : {"last_loop", "", "Last-full"}) {
        bool rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--loop-kv", value}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an invalid --loop-kv");
    }
    failures += check(serve_usage_text("ninfer-serve").find("--loop-kv") != std::string::npos,
                      "serve help omits --loop-kv");
    // --max-concurrency: one request by default, up to 64, or `auto` for as many as fit; MTP takes
    // every count, a block drafter keeps eight, and the queue holds at least as many requests as
    // run.
    {
        const auto single = parse({"ninfer-serve", "model.ninfer"});
        failures += check(single.max_concurrency == 1 && !single.max_concurrency_auto &&
                              single.max_pending_requests == 16,
                          "server changed the default concurrency or queue");
        const auto wide = parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "64"});
        failures += check(wide.max_concurrency == 64 && !wide.max_concurrency_auto &&
                              wide.max_pending_requests == 64,
                          "server did not run 64 requests with a queue of 64");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "64",
                                 "--max-pending-requests", "4"})
                                  .max_pending_requests == 4,
                          "server did not keep an explicit --max-pending-requests");
        const auto fitted = parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "auto"});
        failures += check(fitted.max_concurrency_auto && fitted.max_concurrency == 64 &&
                              make_engine_options(fitted).max_concurrency_auto &&
                              make_engine_options(fitted).max_concurrency == 64,
                          "--max-concurrency auto did not reach the Engine as a bound of 64");
        const auto drafted = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp",
                                    "--draft-tokens", "3", "--max-concurrency", "auto"});
        failures += check(drafted.max_concurrency_auto && drafted.max_concurrency == 64,
                          "--spec mtp bounded --max-concurrency auto below 64");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                 "3", "--max-concurrency", "64"})
                                  .max_concurrency == 64,
                          "--spec mtp refused 64 requests");
        const auto blocked = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                    "--draft-tokens", "4", "--max-concurrency", "auto"});
        failures += check(blocked.max_concurrency_auto && blocked.max_concurrency == 8,
                          "--spec dflash2 did not bound --max-concurrency auto to eight requests");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                 "--draft-tokens", "4", "--max-concurrency", "8"})
                                  .max_concurrency == 8,
                          "--spec dflash2 refused eight requests");
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "4",
                         "--max-concurrency", "9"});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "--spec dflash2 accepted nine requests");
        for (const auto* value : {"0", "65", "Auto", "auto64", ""}) {
            bool rejected = false;
            try { (void)parse({"ninfer-serve", "model.ninfer", "--max-concurrency", value}); }
            catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "server accepted an invalid --max-concurrency");
        }
    }
    // --max-pending-requests regression matrix: explicit zero disables extra admissions beyond
    // --max-concurrency, omitted keeps the default, and invalid values are rejected, never
    // silently replaced by zero or the default.
    {
        const auto plain = parse({"ninfer-serve", "model.ninfer"});
        failures += check(plain.max_pending_requests == 16 && plain.max_pending_requests_given ==
                              false,
                          "omitted --max-pending-requests did not keep the default");
        const auto zero = parse(
            {"ninfer-serve", "model.ninfer", "--max-concurrency", "4", "--max-pending-requests",
             "0"});
        failures += check(zero.max_pending_requests == 0 && zero.max_pending_requests_given &&
                              zero.max_concurrency == 4,
                          "explicit --max-pending-requests 0 did not survive parsing");
        const auto positive = parse({"ninfer-serve", "model.ninfer", "--max-concurrency", "4",
                                     "--max-pending-requests", "8"});
        failures += check(positive.max_pending_requests == 8 && positive.max_pending_requests_given,
                          "a positive --max-pending-requests did not survive parsing");
        for (const auto* value : {"-1", "not-a-number", "1.5", "4294967296", ""}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--max-pending-requests", value});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "server accepted an invalid --max-pending-requests value");
        }
    }
    failures += check(parse({"ninfer-serve", "model.ninfer"}).speculative.automatic &&
                          !parse({"ninfer-serve", "model.ninfer", "--spec", "none"}).speculative.automatic &&
                          !parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3"})
                               .speculative.automatic,
                      "server did not leave the backend to the Engine only without --spec");
    {
        const auto forced = parse({"ninfer-serve", "model.ninfer", "--experts-per-token", "1",
                                   "--expert-token-alpha", "--no-expert-token-alpha"});
        failures += check(forced.hybrid_experts.experts_per_token == 1 &&
                              !forced.hybrid_experts.token_alpha,
                          "server lost the route count or ignored the normalization switch");
    }
    for (const auto* share : {"0", "0.5", "1"}) {
        failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-residency", "host",
                                 "--expert-dma-share", share}).hybrid_experts.dma_share == std::stof(share),
                          "server did not preserve an explicit hybrid DMA share");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-residency", "host",
                             "--expert-dma-share", "auto", "--expert-dma-share", "0.5",
                             "--expert-dma-share", "auto"}).hybrid_experts.dma_share.has_value() == false,
                      "server did not preserve an automatic hybrid DMA share");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-residency", "host",
                             "--expert-host-mib", "24576"}).hybrid_experts.host_bytes ==
                          (24576ULL << 20) &&
                          !parse({"ninfer-serve", "model.ninfer"}).hybrid_experts.host_bytes,
                      "server did not preserve --expert-host-mib");
    {
        bool rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--expert-host-mib", "1.5"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted a fractional --expert-host-mib");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--expert-residency", "host",
                             "--expert-locked-mib", "8192"}).hybrid_experts.locked_bytes ==
                          (8192ULL << 20) &&
                          !parse({"ninfer-serve", "model.ninfer"}).hybrid_experts.locked_bytes,
                      "server did not preserve --expert-locked-mib");
    {
        bool rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--expert-locked-mib", "-1"}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted a negative --expert-locked-mib");
    }
    const auto archive = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                "5", "--ngram-draft-tokens", "63", "--ngram-archive-mib", "512",
                                "--ngram-session-mib", "128", "--ngram-native-sessions"});
    failures += check(archive.speculative.ngram_archive_bytes == (512ULL << 20) &&
                          archive.speculative.ngram_session_bytes == (128ULL << 20) &&
                          archive.ngram_native_sessions,
                      "archive capacities or native opt-in not preserved");
    for (const auto& extra : std::vector<std::vector<std::string>>{
             {"--ngram-native-sessions"},
             {"--ngram-archive-mib", "64"},
             {"--ngram-archive-mib", "512", "--ngram-session-mib", "0"},
             {"--ngram-archive-mib", "18446744073709551615"}}) {
        std::vector<std::string> args{"ninfer-serve",
                                      "model.ninfer",
                                      "--spec",
                                      "mtp",
                                      "--draft-tokens",
                                      "5",
                                      "--ngram-draft-tokens",
                                      "63"};
        args.insert(args.end(), extra.begin(), extra.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid archive contract admitted");
    }
    const auto ngram = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens",
                              "5", "--ngram-draft-tokens", "15", "--ngram-min-match", "12"});
    failures +=
        check(ngram.speculative.ngram_draft_tokens == 15 && ngram.speculative.draft_tokens == 5 &&
                  ngram.speculative.ngram_min_match == 12,
              "ngram and neural widths were not kept separate");
    for (const auto& tail : std::vector<std::vector<std::string>>{
             {"--ngram-draft-tokens", "64"},
             {"--ngram-min-match", "3"},
             {"--max-concurrency", "2", "--ngram-draft-tokens", "63"},
             {"--spec", "none"}}) {
        std::vector<std::string> arguments{"ninfer-serve",
                                           "model.ninfer",
                                           "--spec",
                                           "dflash2",
                                           "--draft-tokens",
                                           "5",
                                           "--ngram-draft-tokens",
                                           "15"};
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        bool rejected = false;
        try {
            (void)parse(arguments);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "unsupported ngram configuration admitted");
    }
    // A width up to 15 fits every batch; wider widths are admitted for one active request only.
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        const auto concurrent =
            parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                   "--ngram-draft-tokens", "15", "--max-concurrency", "4"});
        failures += check(concurrent.speculative.ngram_draft_tokens == 15 &&
                              concurrent.max_concurrency == 4,
                          "ngram with concurrency>1 was not admitted");
        const auto defaulted = parse({"ninfer-serve", "model.ninfer", "--spec", backend,
                                      "--draft-tokens", "3", "--max-concurrency", "8"});
        failures += check(defaulted.speculative.ngram_draft_tokens == 15,
                          "ngram drafting is not on by default beside a drafter");
        const auto disabled = parse({"ninfer-serve", "model.ninfer", "--spec", backend,
                                     "--draft-tokens", "3", "--ngram-draft-tokens", "0"});
        failures += check(disabled.speculative.ngram_draft_tokens == 0,
                          "explicit ngram-off beside a drafter was overridden");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer"}).speculative.ngram_draft_tokens == 0,
                      "ngram default needs a neural backend");
    const auto mtp_wide_concurrent = [&] {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                         "--ngram-draft-tokens", "63", "--max-concurrency", "4"});
        } catch (const std::invalid_argument&) { rejected = true; }
        return rejected;
    }();
    failures += check(mtp_wide_concurrent, "wide MTP ngram with concurrency>1 was admitted");

    const auto mtp_ngram = parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                  "3", "--ngram-draft-tokens", "15"});
    failures += check(mtp_ngram.speculative.draft_tokens == 3 &&
                          mtp_ngram.speculative.ngram_draft_tokens == 15,
                      "MTP and ngram widths were not kept separate");
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        const int neural_limit = 15;
        for (int neural = 1; neural <= neural_limit; ++neural) {
            for (int lookup = 1; lookup <= 63; ++lookup) {
                const auto options =
                    parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens",
                           std::to_string(neural), "--ngram-draft-tokens", std::to_string(lookup)});
                failures += check(options.speculative.draft_tokens == neural &&
                                      options.speculative.ngram_draft_tokens == lookup,
                                  "valid neural/ngram width pair changed");
            }
        }
        for (const auto& tail : std::vector<std::vector<std::string>>{
                 {"--draft-tokens", std::to_string(neural_limit + 1)},
                 {"--ngram-draft-tokens", "-1"},
                 {"--ngram-draft-tokens", "64"},
                 {"--ngram-min-match", "65"}}) {
            std::vector<std::string> arguments{"ninfer-serve",
                                               "model.ninfer",
                                               "--spec",
                                               backend,
                                               "--draft-tokens",
                                               "3",
                                               "--ngram-draft-tokens",
                                               "15"};
            arguments.insert(arguments.end(), tail.begin(), tail.end());
            bool rejected = false;
            try {
                (void)parse(arguments);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "unsupported neural/ngram pair admitted");
        }
        // The GDN conv-record workspace caps a multi-request verify at 16 columns, so any backend
        // rejects an ngram width above 15 once concurrency exceeds one.
        bool wide_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                         "--ngram-draft-tokens", "63", "--max-concurrency", "2"});
        } catch (const std::invalid_argument&) { wide_rejected = true; }
        failures += check(wide_rejected, "wide ngram with concurrency>1 admitted");
        const auto wide_single =
            parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                   "--ngram-draft-tokens", "63", "--max-concurrency", "1"});
        failures += check(wide_single.speculative.ngram_draft_tokens == 63,
                          "wide ngram rejected at concurrency one");
        const auto disabled =
            parse({"ninfer-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                   "--ngram-draft-tokens", "0", "--max-concurrency", "8"});
        failures += check(disabled.speculative.ngram_draft_tokens == 0,
                          "disabled ngram changed multi-slot configuration");
    }
    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(defaults.speculative.ngram_draft_tokens == 0,
                      "ngram is enabled without a neural backend");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.context_cost_presets.empty(),
                      "external context-cost presets are unexpectedly configured by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == ninfer::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == ninfer::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Automatic,
                      "the default hybrid prefix cache did not size KV from free memory");
    failures += check(defaults.context_cache.host_state_slots == ninfer::kDefaultHostStateSlots &&
                          defaults.context_cache.host_kv_capacity_bytes ==
                              ninfer::kDefaultHostKvCapacityBytes,
                      "Host context-cache defaults mismatch");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(!defaults.default_thinking_budget,
                      "thinking budget is unexpectedly limited by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    // Without --default-max-tokens an omitted request limit is derived per request from the Engine's
    // concurrent lane budget, bounded above by --max-context; the flag replaces it with a fixed cap.
    const ServeOptions long_context =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "262144"});
    const RequestLimits derived = request_limits(long_context);
    failures += check(!derived.default_max_tokens && derived.max_context == 262144,
                      "omitted --default-max-tokens did not select the derived lane budget");
    GenerationRequest omitted;
    apply_default_output_limit(omitted, derived);
    failures += check(omitted.derive_output_budget && omitted.max_tokens == 262144,
                      "an omitted limit was not marked for derivation under the context bound");
    const ServeOptions capped = parse(
        {"ninfer-serve", "model.ninfer", "--max-context", "262144", "--default-max-tokens", "4096"});
    GenerationRequest fixed;
    apply_default_output_limit(fixed, request_limits(capped));
    failures += check(!fixed.derive_output_budget && fixed.max_tokens == 4096,
                      "explicit --default-max-tokens was not the default output limit");
    bool zero_default_output_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--default-max-tokens", "0"});
    } catch (const std::invalid_argument&) { zero_default_output_rejected = true; }
    failures += check(zero_default_output_rejected, "--default-max-tokens 0 was accepted");

    failures += check(!defaults.default_reasoning_effort,
                      "a reasoning effort is unexpectedly configured by default");
    const ServeOptions fp16 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp16"});
    failures += check(make_engine_options(fp16).kv_cache == ninfer::KvCacheStorage::Float16,
                      "--kv-dtype fp16 did not reach the Engine as native FP16 KV");
    const ServeOptions fp8 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "fp8"});
    failures += check(fp8.kv_cache == ninfer::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 did not select row-scaled E4M3 KV");
    const ServeOptions nvfp4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninfer::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ServeOptions k8v4 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninfer::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    for (const auto& [name, storage] : {std::pair{"sk4v4", ninfer::KvCacheStorage::SealedK4V4},
                                        std::pair{"sk4v2", ninfer::KvCacheStorage::SealedK4V2},
                                        std::pair{"sk2v2", ninfer::KvCacheStorage::SealedK2V2}}) {
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--kv-dtype", name}).kv_cache == storage,
                  "--kv-dtype sk4v4, sk4v2 or sk2v2 did not select its sealed KV storage");
    }
    const std::string kv_help = serve_usage_text("ninfer-serve");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos &&
                          kv_help.find("sk4v4, sk4v2 or sk2v2") != std::string::npos,
                      "serve help omits a production KV storage mode");

    // Every one of these parses without error whether or not the service carries it to the Engine,
    // so the mapping from parsed options to Engine options is what has to be checked.
    const ninfer::EngineOptions default_engine = make_engine_options(defaults);
    failures += check(!default_engine.prefill_cublas && default_engine.prefill_cublas_projections &&
                          default_engine.speculative.lookup_ngram == 0,
                      "the cuBLAS prefill route or context lookup is on by default in serving");
    const ServeOptions route =
        parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
               "--lookup-ngram", "5", "--lookup-draft-tokens", "127", "--prefill-cublas",
               "--no-prefill-cublas-projections"});
    const ninfer::EngineOptions route_engine = make_engine_options(route);
    failures += check(route_engine.speculative.lookup_ngram == 5 &&
                          route_engine.speculative.lookup_draft_tokens == 127 &&
                          route_engine.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          route_engine.speculative.draft_tokens == 3,
                      "--lookup-ngram or its width did not reach the Engine options next to --spec");
    failures += check(route_engine.prefill_cublas && !route_engine.prefill_cublas_projections,
                      "the cuBLAS prefill controls did not reach the Engine options");
    failures += check(!default_engine.gumbel_sampling &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                     "--gumbel-sampling"}))
                              .gumbel_sampling,
                      "--gumbel-sampling did not reach the Engine options");
    failures += check(!default_engine.gguf_shared_scales &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                     "--gguf-shared-scales"}))
                              .gguf_shared_scales,
                      "--gguf-shared-scales is on by default or did not reach the Engine options");
    failures += check(!default_engine.int4_w4a8 &&
                          make_engine_options(parse({"ninfer-serve", "model.ninfer", "--int4-w4a8"}))
                              .int4_w4a8,
                      "--int4-w4a8 is on by default or did not reach the Engine options");
    for (const char* flag : {"--prefill-cublas", "--no-prefill-cublas-projections", "--lookup-ngram",
                             "--gguf-shared-scales", "--int4-w4a8"}) {
        failures += check(kv_help.find(flag) != std::string::npos,
                          "serve help omits an accepted prefill or drafting control");
    }
    // The prompt routes and the n-gram reads: lossless ones on by default, each reaching the Engine.
    failures +=
        check(default_engine.prefill_tail == ninfer::PrefillTail::Exact &&
                  default_engine.prefill_tail_rows == 0 && default_engine.iq1m_expert_matrix &&
                  !default_engine.first_token_expert_guard && default_engine.ngram_table.dedupe &&
                  default_engine.ngram_table.read_ahead,
              "the exact prefill tail, IQ1_M matrix route or n-gram read savings are off "
              "by default in serving");
    const ninfer::EngineOptions plain = make_engine_options(
        parse({"ninfer-serve", "model.ninfer", "--prefill-tail", "full", "--iq1m-experts", "vector",
               "--ngram-dedupe", "off", "--ngram-read-ahead", "off", "--bos-expert-guard"}));
    failures += check(plain.prefill_tail == ninfer::PrefillTail::Full &&
                          !plain.iq1m_expert_matrix && plain.first_token_expert_guard &&
                          !plain.ngram_table.dedupe && !plain.ngram_table.read_ahead,
                      "the prompt-route or n-gram read flags did not reach the Engine options");
    const ninfer::EngineOptions rows =
        make_engine_options(parse({"ninfer-serve", "model.ninfer", "--prefill-tail", "512"}));
    failures += check(rows.prefill_tail == ninfer::PrefillTail::Rows && rows.prefill_tail_rows == 512,
                      "--prefill-tail N did not reach the Engine options");
    for (const char* flag : {"--prefill-tail", "--iq1m-experts", "--bos-expert-guard",
                             "--ngram-dedupe", "--ngram-read-ahead"}) {
        failures += check(kv_help.find(flag) != std::string::npos,
                          "serve help omits a prompt-route or n-gram read flag");
    }

    // rk8v4 still parses to its storage value; the engine rejects it in
    // target_kv_cache_profile so the failure names the unported feature rather than an
    // unknown --kv-dtype token.
    const ServeOptions rotor = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk8v4"});
    failures += check(rotor.kv_cache == ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                      "--kv-dtype rk8v4 did not select rotated K8/V4 storage");
    failures += check(defaults.kv_cache == ninfer::KvCacheStorage::BFloat16,
                      "rk8v4 unexpectedly changed the default KV storage");
    const ServeOptions lloyd = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4"});
    failures += check(lloyd.kv_cache == ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value,
                      "--kv-dtype rk4v4 did not select rotated Lloyd-Max K4/V4 storage");
    const ServeOptions e8 = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk4v4-e8"});
    failures += check(e8.kv_cache == ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8,
                      "--kv-dtype rk4v4-e8 did not select rotated K4/V4 E8 storage");
    failures += check(kv_help.find("rk4v4-e8") != std::string::npos,
                      "serve help omits --kv-dtype rk4v4-e8");
    const ServeOptions root = parse({"ninfer-serve", "model.ninfer", "--kv-dtype", "rk2v4-e8"});
    failures += check(root.kv_cache == ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value,
                      "--kv-dtype rk2v4-e8 did not select rotated E8-root key storage");
    failures += check(kv_help.find("rk2v4-e8") != std::string::npos,
                      "serve help omits --kv-dtype rk2v4-e8");
    const ServeOptions yarn = parse({"ninfer-serve", "model.ninfer", "--rope-yarn"});
    failures += check(yarn.rope_yarn && !defaults.rope_yarn, "--rope-yarn did not select YaRN");
    failures += check(defaults.rope_yarn_factor == 1.0F, "serving YaRN factor must default to 1");
    for (const auto* factor : {"1", "2.5", "4"}) {
        const ServeOptions fixed =
            parse({"ninfer-serve", "model.ninfer", "--rope-yarn-factor", factor});
        failures += check(fixed.rope_yarn_factor == std::stof(factor) &&
                              fixed.max_context == 8192 &&
                              make_engine_options(fixed).rope_yarn_factor == std::stof(factor),
                          "a YaRN factor must reach the Engine without growing the context");
    }
    for (const char* factor : std::initializer_list<const char*>{
             "0", "0.99", "4.01", "-1", "nan", "inf", "-inf", "1e999", "2x", "", nullptr}) {
        bool rejected = false;
        try {
            if (factor == nullptr) {
                (void)parse({"ninfer-serve", "model.ninfer", "--rope-yarn-factor"});
            } else {
                (void)parse({"ninfer-serve", "model.ninfer", "--rope-yarn-factor", factor});
            }
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid or missing YaRN factor was accepted");
    }
    const ServeOptions wddm = parse({"ninfer-serve", "model.ninfer", "--wddm-evictable-budget"});
    failures += check(wddm.wddm_evictable_budget && !defaults.wddm_evictable_budget,
                      "--wddm-evictable-budget did not select the WDDM budget");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    const ServeOptions context_cost =
        parse({"ninfer-serve", "model.ninfer", "--context-cost-presets", "local-costs.json"});
    failures += check(context_cost.context_cost_presets == "local-costs.json",
                      "--context-cost-presets did not preserve its path");

    const ServeOptions thinking_budget =
        parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    bool zero_thinking_budget_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--default-thinking-budget", "0"});
    } catch (const std::invalid_argument&) { zero_thinking_budget_rejected = true; }
    failures += check(zero_thinking_budget_rejected, "zero --default-thinking-budget was accepted");
    const ServeOptions answer_reserve =
        parse({"ninfer-serve", "model.ninfer", "--thinking-answer-reserve", "256"});
    failures += check(defaults.thinking_answer_reserve == 512 &&
                          answer_reserve.thinking_answer_reserve == 256,
                      "--thinking-answer-reserve did not preserve its value");
    failures += check(defaults.thinking_budget_message.empty(),
                      "thinking budget message is unexpectedly configured by default");
    const ServeOptions thinking_message =
        parse({"ninfer-serve", "model.ninfer", "--thinking-budget-message",
               "Time to stop thinking. I must act now:"});
    failures += check(thinking_message.thinking_budget_message ==
                          "Time to stop thinking. I must act now:",
                      "--thinking-budget-message did not preserve its value");
    bool empty_thinking_message_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--thinking-budget-message", ""});
    } catch (const std::invalid_argument&) { empty_thinking_message_rejected = true; }
    failures += check(empty_thinking_message_rejected, "empty --thinking-budget-message accepted");

    const ServeOptions reasoning_effort =
        parse({"ninfer-serve", "model.ninfer", "--default-reasoning-effort", "low"});
    failures += check(reasoning_effort.default_reasoning_effort == RequestedReasoningEffort::Low,
                      "--default-reasoning-effort did not preserve its value");
    failures += check(!parse({"ninfer-serve", "model.ninfer"}).default_reasoning_effort,
                      "the server default reasoning effort is not unset by default");
    for (const std::vector<std::string>& rejected :
         {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--default-reasoning-effort",
                                   "extreme"},
          std::vector<std::string>{"ninfer-serve", "model.ninfer", "--no-thinking",
                                   "--default-reasoning-effort", "low"}}) {
        bool thrown = false;
        try {
            (void)parse(rejected);
        } catch (const std::invalid_argument&) { thrown = true; }
        failures += check(thrown, "an invalid --default-reasoning-effort was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--no-thinking",
                             "--default-reasoning-effort", "none"})
                              .default_reasoning_effort == RequestedReasoningEffort::None,
                      "--default-reasoning-effort none was refused beside --no-thinking");

    failures += check(parse({"ninfer-serve", "model.ninfer"}).reasoning_loop ==
                          ninfer::ReasoningLoopAction::Off,
                      "the reasoning-loop guard is not off by default");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "stop"}).reasoning_loop ==
                ninfer::ReasoningLoopAction::Stop &&
            parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "conclude"})
                    .reasoning_loop == ninfer::ReasoningLoopAction::Conclude &&
            parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "off"}).reasoning_loop ==
                ninfer::ReasoningLoopAction::Off,
        "--reasoning-loop did not select its action");
    bool bad_reasoning_loop_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--reasoning-loop", "on"});
    } catch (const std::invalid_argument&) { bad_reasoning_loop_rejected = true; }
    failures += check(bad_reasoning_loop_rejected, "--reasoning-loop on was accepted");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto options = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash2",
                                    "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures += check(options.speculative.backend == ninfer::SpeculativeBackend::DFlash2 &&
                              options.speculative.draft_tokens == k &&
                              options.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                          "serve options did not preserve DFlash2 configuration");
    }

    for (const auto k : {6U, 15U}) {
        const auto options =
            parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", std::to_string(k)});
        failures += check(options.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                              options.speculative.draft_tokens == k,
                          "serve options did not accept an MTP window past five");
        // Without a selection the load picks the artifact's proposal head when it stores one.
        failures += check(options.speculative.proposal_head == ninfer::ProposalHead::Auto,
                          "an unselected draft head was not automatic");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                             "3", "--full-draft-head"})
                              .speculative.proposal_head == ninfer::ProposalHead::Full,
                      "--full-draft-head did not select the full head");
    for (const char* head : {"--lm-head-draft", "--full-draft-head"}) {
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", head});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a draft head without --spec was accepted");
    }
    bool mtp_sixteen_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "16"});
    } catch (const std::invalid_argument&) { mtp_sixteen_rejected = true; }
    failures += check(mtp_sixteen_rejected, "an MTP window of 16 was accepted");

    const ServeOptions dflash_vision = parse(
        {"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15", "--vision"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash &&
                          dflash_vision.speculative.draft_tokens == 15,
                      "serve options did not preserve combined DFlash and Vision features");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"ninfer-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--usage-chunk-choice",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--log-stats-panel",
                                           "off",
                                           "--preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.context_cache.host_state_slots == 0 &&
                          configured.context_cache.host_kv_capacity_bytes == 0,
                      "root-only server mode retained default Host capacities");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(!defaults.webui_mcp_proxy,
                      "the WebUI MCP relay reaches arbitrary hosts and must be off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--webui-mcp-proxy"}).webui_mcp_proxy,
                      "--webui-mcp-proxy did not enable the relay");
    failures += check(serve_usage_text("ninfer-serve").find("--webui-mcp-proxy") !=
                          std::string::npos,
                      "serve help omits --webui-mcp-proxy");
    {
        const auto directory = std::filesystem::temp_directory_path();
        const auto write     = [&](const char* name, const char* text) {
            const auto path = directory / name;
            std::ofstream(path, std::ios::binary) << text;
            return path.string();
        };
        const std::string settings = write("ninfer-ui-settings.json",
                                           R"({"mcpServers": "[{\"url\": \"http://127.0.0.1:9000/mcp\"}]",
                                               "theme": "dark"})");
        const std::string array    = write("ninfer-ui-settings-array.json", "[1, 2]");
        const std::string broken   = write("ninfer-ui-settings-broken.json", "{\"theme\": ");
        const ServeOptions configured_ui =
            parse({"ninfer-serve", "model.ninfer", "--ui-config-file", settings});
        failures += check(defaults.ui_settings.empty(), "WebUI settings without --ui-config-file");
        failures += check(configured_ui.ui_settings ==
                              R"({"mcpServers":"[{\"url\": \"http://127.0.0.1:9000/mcp\"}]","theme":"dark"})",
                          "--ui-config-file did not keep the file's settings as compact JSON");
        const auto rejected_ui = [&](const std::string& path) {
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--ui-config-file", path});
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures += check(rejected_ui(array) && rejected_ui(broken) &&
                              rejected_ui((directory / "ninfer-ui-settings-missing.json").string()),
                          "--ui-config-file accepted a non-object, malformed or missing file");
        for (const char* name : {"ninfer-ui-settings.json", "ninfer-ui-settings-array.json",
                                 "ninfer-ui-settings-broken.json"}) {
            std::filesystem::remove(directory / name);
        }
    }
    failures += check(configured.usage_chunk_choice,
                      "--usage-chunk-choice did not reach serving options");
    failures += check(configured.preserve_thinking == true,
                      "--preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(!configured.log_stats_panel && !configured.log_stats_graph &&
                          !parse({"ninfer-serve", "model.ninfer"}).log_stats_panel &&
                          parse({"ninfer-serve", "model.ninfer", "--log-stats-panel", "on"})
                                  .log_stats_panel &&
                          !parse({"ninfer-serve", "model.ninfer", "--log-stats-panel", "on"})
                               .log_stats_graph &&
                          parse({"ninfer-serve", "model.ninfer", "--log-stats-panel", "graph"})
                                  .log_stats_panel &&
                          parse({"ninfer-serve", "model.ninfer", "--log-stats-panel", "graph"})
                              .log_stats_graph,
                      "--log-stats-panel did not reach serving options or is not off by default");
    bool invalid_panel_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--log-stats-panel", "yes"});
    } catch (const std::invalid_argument&) { invalid_panel_rejected = true; }
    failures +=
        check(invalid_panel_rejected, "--log-stats-panel accepted a value other than on|off");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    // Media URLs are fetched only on request: --media-urls SIZE turns them on, 0 keeps them off.
    failures += check(defaults.media_url_max_bytes == 0, "media URLs are not off by default");
    for (const auto& [text, bytes] : std::vector<std::pair<std::string, std::size_t>>{
             {"0", 0},
             {"4096B", 4096},
             {"512K", 512ULL << 10},
             {"512kb", 512ULL << 10},
             {"512KiB", 512ULL << 10},
             {"20M", 20ULL << 20},
             {"20MiB", 20ULL << 20},
             {"1.5M", 3ULL << 19},
             {"0.25G", 256ULL << 20},
             {"256M", 256ULL << 20}}) {
        const ServeOptions sized = parse({"ninfer-serve", "model.ninfer", "--media-urls", text});
        if (sized.media_url_max_bytes != bytes) {
            std::cerr << "--media-urls " << text << " gave " << sized.media_url_max_bytes << '\n';
            ++failures;
        }
    }
    for (const char* text : {"20", "M", "-1M", "+1M", "1.M", ".5M", "20X", "1 M", "0M",
                             "0.0000001K", "1.1234567M", "257M", "1G", "99999999999999999999G"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--media-urls", text});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) {
            std::cerr << "--media-urls accepted " << text << '\n';
            ++failures;
        }
    }

    const ServeOptions logging = parse({"ninfer-serve", "model.ninfer", "--log-level", "debug"});
    failures += check(logging.log_level == ninfer::product::LogLevel::Debug,
                      "log level did not reach serving options");

    const ServeOptions context_cache =
        parse({"ninfer-serve", "model.ninfer", "--device-state-slots", "3", "--host-state-slots",
               "5", "--host-kv-mib", "64", "--max-private-continuations", "9",
               "--max-shared-prefixes", "4", "--max-long-anchors-per-continuation", "2"});
    failures += check(context_cache.context_cache.enabled &&
                          context_cache.context_cache.device_state_slots == 3 &&
                          context_cache.context_cache.host_state_slots == 5 &&
                          context_cache.context_cache.host_kv_capacity_bytes == (64ULL << 20) &&
                          context_cache.context_cache.max_private_continuations == 9 &&
                          context_cache.context_cache.max_shared_prefixes == 4 &&
                          context_cache.context_cache.max_long_anchors_per_continuation == 2,
                      "context-cache capacities did not reach serving options");
    const ServeOptions host_cache_budget =
        parse({"ninfer-serve", "model.ninfer", "--host-cache-mib", "24576",
               "--max-private-continuations", "32", "--max-long-anchors-per-continuation", "8"});
    failures += check(
        host_cache_budget.context_cache.enabled &&
            host_cache_budget.context_cache.host_cache_budget_bytes == (24576ULL << 20) &&
            // The budget mode owns the two RAM components; the parse layer must leave them at
            // their defaults rather than half-apply a rejected alternative.
            host_cache_budget.context_cache.host_state_slots == ninfer::kDefaultHostStateSlots &&
            host_cache_budget.context_cache.host_kv_capacity_bytes ==
                ninfer::kDefaultHostKvCapacityBytes,
        "host cache budget did not reach serving options");
    bool budget_with_state_slots_rejected = false;
    try {
        (void)parse(
            {"ninfer-serve", "model.ninfer", "--host-cache-mib", "64", "--host-state-slots", "5"});
    } catch (const std::invalid_argument&) { budget_with_state_slots_rejected = true; }
    failures +=
        check(budget_with_state_slots_rejected, "host cache budget accepted --host-state-slots");
    bool budget_with_host_kv_rejected = false;
    try {
        (void)parse(
            {"ninfer-serve", "model.ninfer", "--host-cache-mib", "64", "--host-kv-mib", "64"});
    } catch (const std::invalid_argument&) { budget_with_host_kv_rejected = true; }
    failures += check(budget_with_host_kv_rejected, "host cache budget accepted --host-kv-mib");
    failures += check(
        !host_cache_budget.context_cache.host_cache_sharing.has_value() &&
            parse({"ninfer-serve", "model.ninfer", "--host-cache-sharing"})
                    .context_cache.host_cache_sharing == true &&
            parse({"ninfer-serve", "model.ninfer", "--host-cache-sharing",
                   "--no-host-cache-sharing"})
                    .context_cache.host_cache_sharing == false,
        "--host-cache-sharing did not reach serving options");
    failures += check(
        !host_cache_budget.context_cache.stable_prefill &&
            parse({"ninfer-serve", "model.ninfer", "--stable-prefill"}).context_cache.stable_prefill &&
            !parse({"ninfer-serve", "model.ninfer", "--stable-prefill", "--no-stable-prefill"})
                 .context_cache.stable_prefill,
        "--stable-prefill did not reach serving options");
    bool disabled_sharing_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--host-cache-sharing"});
    } catch (const std::invalid_argument&) { disabled_sharing_rejected = true; }
    failures += check(disabled_sharing_rejected, "--no-prefix-reuse accepted --host-cache-sharing");
    failures += check(!parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse"})
                           .context_cache.host_cache_sharing.has_value(),
                      "--no-prefix-reuse set --host-cache-sharing");
    const ServeOptions automatic_host_cache =
        parse({"ninfer-serve", "model.ninfer", "--host-cache-mib", "auto",
               "--host-cache-reserve-mib", "4096", "--host-cache-max-mib", "16384",
               "--host-cache-percent", "40"});
    failures += check(automatic_host_cache.context_cache.host_cache_auto &&
                          !automatic_host_cache.context_cache.host_cache_budget_bytes &&
                          automatic_host_cache.context_cache.host_cache_reserve_bytes ==
                              (4096ULL << 20) &&
                          automatic_host_cache.context_cache.host_cache_max_bytes ==
                              (16384ULL << 20) &&
                          automatic_host_cache.context_cache.host_cache_percent == 40U,
                      "--host-cache-mib auto and its bounds did not reach serving options");
    for (const char* bound : {"--host-cache-reserve-mib", "--host-cache-max-mib",
                              "--host-cache-percent"}) {
        bool bound_without_auto_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--host-cache-mib", "8192", bound, "50"});
        } catch (const std::invalid_argument&) { bound_without_auto_rejected = true; }
        failures += check(bound_without_auto_rejected,
                          "a bound of the automatic host cache was accepted without it");
    }
    bool percent_out_of_range_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--host-cache-mib", "auto",
                     "--host-cache-percent", "101"});
    } catch (const std::invalid_argument&) { percent_out_of_range_rejected = true; }
    failures += check(percent_out_of_range_rejected, "--host-cache-percent 101 was accepted");
    bool disabled_budget_rejected = false;
    try {
        (void)parse(
            {"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--host-cache-mib", "64"});
    } catch (const std::invalid_argument&) { disabled_budget_rejected = true; }
    failures +=
        check(disabled_budget_rejected, "root-only server mode accepted a host cache budget");
    bool disabled_cache_capacity_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--host-kv-mib", "64"});
    } catch (const std::invalid_argument&) { disabled_cache_capacity_rejected = true; }
    failures += check(disabled_cache_capacity_rejected,
                      "root-only server mode accepted context-cache capacity options");

    const ServeOptions disk = parse({"ninfer-serve", "model.ninfer", "--disk-kv-path", "/tmp/l3",
                                     "--disk-kv-gib", "3", "--disk-kv-restore"});
    failures += check(disk.context_cache.disk_kv_path == "/tmp/l3" &&
                          disk.context_cache.disk_kv_capacity_bytes == (3ULL << 30U) &&
                          disk.context_cache.disk_kv_restore,
                      "disk tier options did not reach serving options");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--disk-kv-path", "/tmp/l3",
                             "--disk-kv-directstorage"})
                          .context_cache.disk_kv_directstorage,
                      "--disk-kv-directstorage did not reach serving options");
    failures += check(defaults.context_cache.disk_kv_path.empty() &&
                          !defaults.context_cache.disk_kv_restore &&
                          !defaults.context_cache.disk_kv_directstorage,
                      "the disk tier must be off by default");
    failures += check(!defaults.context_cache.rolling_retention &&
                          parse({"ninfer-serve", "model.ninfer", "--context-cache-policy",
                                 "rolling"})
                              .context_cache.rolling_retention &&
                          !parse({"ninfer-serve", "model.ninfer", "--context-cache-policy",
                                  "default"})
                               .context_cache.rolling_retention,
                      "the rolling retention policy did not reach serving options");
    failures += check(!defaults.context_cache.release_diverged_checkpoints &&
                          parse({"ninfer-serve", "model.ninfer", "--release-diverged-checkpoints"})
                              .context_cache.release_diverged_checkpoints,
                      "--release-diverged-checkpoints did not reach serving options");
    for (const auto& invalid : std::vector<std::vector<std::string>>{
             {"--context-cache-policy", "lru"},
             {"--context-cache-policy", "rolling", "--no-prefix-reuse"},
             {"--release-diverged-checkpoints", "--no-prefix-reuse"},
             {"--chat-template", ""},
             {"--disk-kv-restore"},
             {"--disk-kv-directstorage"},
             {"--disk-kv-gib", "8"},
             {"--disk-kv-path", "/tmp/l3", "--disk-kv-gib", "0"},
             {"--disk-kv-path", "/tmp/l3", "--no-prefix-reuse"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        args.insert(args.end(), invalid.begin(), invalid.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an inconsistent disk tier configuration was accepted");
    }
    const ServeOptions no_slots = parse({"ninfer-serve", "model.ninfer"});
    failures += check(no_slots.slot_save_path.empty() && !no_slots.auto_save_evicted,
                      "slot persistence was on by default");
    const ServeOptions slots = parse(
        {"ninfer-serve", "model.ninfer", "--slot-save-path", "sessions", "--auto-save-evicted"});
    failures += check(slots.slot_save_path == "sessions" && slots.auto_save_evicted,
                      "slot persistence options did not reach serving options");
    const auto rejected = [&](std::vector<std::string> argv) {
        try {
            (void)parse(std::move(argv));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--auto-save-evicted"}),
                      "--auto-save-evicted was accepted without --slot-save-path");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--slot-save-path", ""}),
                      "an empty --slot-save-path was accepted");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--no-prefix-reuse",
                                "--slot-save-path", "sessions"}),
                      "--slot-save-path was accepted with prefix reuse disabled");
    failures += check(rejected({"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching",
                                "--slot-save-path", "sessions"}),
                      "--slot-save-path was accepted with the hybrid prefix cache, which has no "
                      "catalog cells");
    failures += check(serve_usage_text("ninfer-serve").find("--slot-save-path") !=
                          std::string::npos,
                      "serve help omits --slot-save-path");

    failures += check(!parse({"ninfer-serve", "model.ninfer"}).auto_prefix_grid,
                      "automatic prefix grid was on without --auto-prefix-grid");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--auto-prefix-grid"}).auto_prefix_grid,
              "--auto-prefix-grid did not reach serving options");
    bool grid_without_reuse_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--auto-prefix-grid"});
    } catch (const std::invalid_argument&) { grid_without_reuse_rejected = true; }
    failures += check(grid_without_reuse_rejected,
                      "--auto-prefix-grid was accepted with prefix reuse disabled");
    // Hybrid prefix cache selection and its own capacities.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).context_cache.mode ==
                          ninfer::ContextCacheMode::Hybrid,
                      "the default prefix cache must be the hybrid prefix cache");
    const ServeOptions hybrid =
        parse({"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching", "--host-cache-mib",
               "4096", "--device-snapshot-slots", "3", "--cache-taps-per-request", "5",
               "--cache-tap-ladder", "8192", "--cache-tap-min-gap", "512"});
    failures += check(hybrid.context_cache.enabled &&
                          hybrid.context_cache.mode == ninfer::ContextCacheMode::Hybrid &&
                          hybrid.context_cache.host_cache_budget_bytes == (4096ULL << 20) &&
                          hybrid.context_cache.hybrid.device_snapshot_slots == 3 &&
                          hybrid.context_cache.hybrid.max_new_taps == 5 &&
                          hybrid.context_cache.hybrid.tap_ladder_tokens == 8192 &&
                          hybrid.context_cache.hybrid.tap_min_gap_tokens == 512,
                      "hybrid prefix-cache options did not reach serving options");
    // The mode alone is a complete configuration: the KV pool defaults to free VRAM (the Device
    // block cache) and every hybrid tuning value is left for the Engine to derive.
    const ServeOptions hybrid_minimal =
        parse({"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching"});
    failures += check(hybrid_minimal.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          hybrid_minimal.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes &&
                          !hybrid_minimal.context_cache.host_cache_budget_bytes &&
                          !hybrid_minimal.context_cache.hybrid.device_snapshot_slots &&
                          !hybrid_minimal.context_cache.hybrid.max_new_taps &&
                          !hybrid_minimal.context_cache.hybrid.tap_ladder_tokens &&
                          !hybrid_minimal.context_cache.hybrid.tap_min_gap_tokens,
                      "hybrid mode alone must size KV automatically and leave tuning derived");
    // The option that named the hybrid cache reaches the server, which refuses it for a family
    // without that cache; the default names none.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).hybrid_cache_flag.empty() &&
                          hybrid.hybrid_cache_flag == "--use-alt-prefix-caching" &&
                          parse({"ninfer-serve", "model.ninfer", "--cache-tap-ladder", "8192"})
                                  .hybrid_cache_flag == "--cache-tap-ladder",
                      "the option naming the hybrid prefix cache was not recorded");
    const ServeOptions hybrid_explicit_kv =
        parse({"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching", "--max-context", "8192",
               "--kv-capacity", "16384", "--host-cache-mib", "0"});
    failures += check(hybrid_explicit_kv.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          hybrid_explicit_kv.kv_capacity.explicit_tokens == 16384 &&
                          hybrid_explicit_kv.context_cache.host_cache_budget_bytes == 0U,
                      "hybrid mode must keep an explicit KV capacity and a zero Host budget");
    const ServeOptions catalog =
        parse({"ninfer-serve", "model.ninfer", "--use-original-prefix-caching"});
    failures += check(catalog.context_cache.mode == ninfer::ContextCacheMode::Legacy &&
                          catalog.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          catalog.kv_capacity.explicit_tokens == catalog.max_context,
                      "the checkpoint catalog must keep the explicit max-context KV capacity");
    // Past eight requests one window holds too few pages for each request to have one.
    for (const char* requests : {"8", "9", "64"}) {
        const ServeOptions wide = parse({"ninfer-serve", "model.ninfer", "--devices", "0,1",
                                         "--max-concurrency", requests});
        const bool automatic   = std::string_view(requests) != "8";
        const std::string message =
            std::string("the checkpoint catalog at ") + requests +
            (automatic ? " requests must size its KV pool to free memory"
                       : " requests must keep the explicit max-context KV capacity");
        const ninfer::KvCapacityPolicy& kv = wide.kv_capacity;
        const bool held = automatic ? kv.mode == ninfer::KvCapacityMode::Automatic
                                    : kv.mode == ninfer::KvCapacityMode::Explicit &&
                                          kv.explicit_tokens == wide.max_context;
        failures += check(wide.context_cache.mode == ninfer::ContextCacheMode::Legacy && held,
                          message.c_str());
    }
    const ServeOptions wide_explicit =
        parse({"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--max-concurrency", "64",
               "--kv-capacity", "131072"});
    failures += check(wide_explicit.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          wide_explicit.kv_capacity.explicit_tokens == 131072,
                      "a given --kv-capacity must stand past eight requests");
    // Without a named mode, what only the checkpoint catalog serves selects it: one of its
    // options, pipeline stages, disabled prefix reuse or a graft.
    for (const std::vector<std::string>& catalog_selector :
         std::vector<std::vector<std::string>>{{"--device-state-slots", "2"},
                                               {"--host-kv-mib", "64"},
                                               {"--progress-anchor-tokens", "4096"},
                                               {"--no-endpoint-anchors"},
                                               {"--auto-prefix-grid"},
                                               {"--slot-save-path", "sessions"},
                                               {"--devices", "0,1"},
                                               {"--no-prefix-reuse"},
                                               {"--graft", "notes=notes.graft"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
        arguments.insert(arguments.end(), catalog_selector.begin(), catalog_selector.end());
        const ServeOptions selected = parse(std::move(arguments));
        const std::string message =
            catalog_selector.front() + " did not select the checkpoint catalog";
        failures += check(selected.context_cache.mode == ninfer::ContextCacheMode::Legacy &&
                              selected.kv_capacity.mode == ninfer::KvCapacityMode::Explicit,
                          message.c_str());
    }
    for (const std::vector<std::string>& legacy_flag :
         std::vector<std::vector<std::string>>{{"--device-state-slots", "2"},
                                               {"--host-state-slots", "2"},
                                               {"--host-kv-mib", "64"},
                                               {"--max-private-continuations", "4"},
                                               {"--max-shared-prefixes", "4"},
                                               {"--max-long-anchors-per-continuation", "2"},
                                               {"--long-anchor-spacing", "0"},
                                               {"--auto-long-anchors"},
                                               {"--branch-anchors"},
                                               {"--no-endpoint-anchors"},
                                               {"--progress-anchor-tokens", "4096"},
                                               {"--auto-prefix-grid"},
                                               {"--derive-session-keys"},
                                               {"--context-cache-policy", "rolling"},
                                               {"--release-diverged-checkpoints"},
                                               {"--thorough-admission-search"},
                                               {"--recency-eviction"},
                                               {"--value-aware-demote"},
                                               {"--disk-kv-path", "/tmp/l3"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer",
                                           "--use-alt-prefix-caching"};
        arguments.insert(arguments.end(), legacy_flag.begin(), legacy_flag.end());
        bool rejected = false;
        try {
            (void)parse(std::move(arguments));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "hybrid prefix cache accepted a Legacy capacity flag");
    }
    // The cache file resolves to an absolute path at launch, so the shutdown save writes where
    // startup read. A path with backslashes and a drive, as a Windows shell passes a quoted
    // argument, names the same file.
    const auto cache_file = [&](std::vector<std::string> extra) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer",
                                           "--use-alt-prefix-caching"};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        return parse(std::move(arguments)).context_cache.hybrid.persistent_file;
    };
    failures +=
        check(cache_file({"--prefix-cache-file", "file.cache"}) ==
                  (std::filesystem::current_path() / "file.cache").lexically_normal(),
              "a relative --prefix-cache-file did not resolve against the launch directory");
    const std::filesystem::path absolute =
        (std::filesystem::temp_directory_path() / "ninfer-serve-options.cache").lexically_normal();
    failures += check(cache_file({"--prefix-cache-file", absolute.string()}) == absolute,
                      "an absolute --prefix-cache-file was not kept as given");
    const auto rejected_cache_file = [&](std::vector<std::string> extra) {
        try {
            (void)cache_file(std::move(extra));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(rejected_cache_file({"--prefix-cache-file",
                                           (std::filesystem::temp_directory_path() /
                                            "ninfer-missing-directory-for-test" / "file.cache")
                                               .string()}),
                      "--prefix-cache-file accepted a file in a directory that does not exist");
    failures += check(rejected_cache_file(
                          {"--prefix-cache-file", std::filesystem::temp_directory_path().string()}),
                      "--prefix-cache-file accepted a directory");
    failures +=
        check(rejected_cache_file({"--prefix-cache-file", "file.cache", "--host-cache-mib", "0"}),
              "--prefix-cache-file was accepted without a Host tier to save");
    for (const std::vector<std::string>& hybrid_flag :
         std::vector<std::vector<std::string>>{{"--prefix-cache-file", "file.cache"},
                                               {"--device-snapshot-slots", "2"},
                                               {"--cache-taps-per-request", "2"},
                                               {"--cache-tap-ladder", "2048"},
                                               {"--cache-tap-min-gap", "64"},
                                               {"--prefix-cache-file", "file.cache",
                                                "--cache-tap-ladder", "2048"},
                                               {"--cache-tap-ladder", "2048",
                                                "--prefix-cache-file", "file.cache"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
        arguments.insert(arguments.end(), hybrid_flag.begin(), hybrid_flag.end());
        failures += check(parse(arguments).context_cache.mode == ninfer::ContextCacheMode::Hybrid,
                          "a hybrid prefix-cache flag did not keep the default hybrid cache");
        // The cache file alone also serves the families with an Engine core of their own, whose
        // caches the catalog's options configure: it parses beside them, the flags recorded for
        // the server's refusal in the other families.
        const bool file_alone = hybrid_flag.size() == 2 && hybrid_flag[0] == "--prefix-cache-file";
        for (const std::vector<std::string>& catalog_selector :
             std::vector<std::vector<std::string>>{{"--use-original-prefix-caching"},
                                                   {"--host-kv-mib", "64"},
                                                   {"--disk-kv-path", "kv"}}) {
            std::vector<std::string> mixed = arguments;
            mixed.insert(mixed.end(), catalog_selector.begin(), catalog_selector.end());
            if (file_alone) {
                const ServeOptions options = parse(std::move(mixed));
                failures += check(
                    options.context_cache.mode == ninfer::ContextCacheMode::Legacy &&
                        options.hybrid_cache_flag == "--prefix-cache-file" &&
                        options.catalog_cache_flag == catalog_selector[0] &&
                        options.context_cache.hybrid.persistent_file ==
                            (std::filesystem::current_path() / "file.cache").lexically_normal(),
                    "--prefix-cache-file beside a catalog option was not kept for the server");
                continue;
            }
            bool rejected = false;
            try {
                (void)parse(std::move(mixed));
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(
                rejected, "a hybrid prefix-cache flag was accepted with the checkpoint catalog");
        }
    }
    bool hybrid_without_reuse_rejected = false;
    try {
        (void)parse(
            {"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching", "--no-prefix-reuse"});
    } catch (const std::invalid_argument&) { hybrid_without_reuse_rejected = true; }
    failures += check(hybrid_without_reuse_rejected,
                      "hybrid prefix cache was accepted together with --no-prefix-reuse");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--use-original-prefix-caching",
                             "--host-kv-mib", "64"})
                              .context_cache.mode == ninfer::ContextCacheMode::Legacy,
                      "--use-original-prefix-caching did not keep the checkpoint catalog");
    bool both_caches_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--use-original-prefix-caching",
                     "--use-alt-prefix-caching"});
    } catch (const std::invalid_argument&) { both_caches_rejected = true; }
    failures += check(both_caches_rejected, "both prefix caching systems were accepted together");
    failures += check(
        parse({"ninfer-serve", "model.ninfer", "--use-alt-prefix-caching", "--devices", "0,1"})
                .context_cache.mode == ninfer::ContextCacheMode::Hybrid,
        "--use-alt-prefix-caching did not keep the hybrid cache over two devices");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1"})
                              .context_cache.mode == ninfer::ContextCacheMode::Legacy,
                      "two devices did not select the checkpoint catalog by default");

    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "20", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");
    bool oversized_top_k_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--top-k", "65"});
    } catch (const std::invalid_argument&) { oversized_top_k_rejected = true; }
    failures += check(oversized_top_k_rejected,
                      "server accepted top_k beyond the executable candidate domain");

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(request, defaults);
    failures += check(!semantics.reasoning_effort && semantics.enable_thinking == true,
                      "omitted thinking did not resolve to the enabled template default");
    failures +=
        check(to_request_options(request, defaults, semantics, true).execution.allow_prefix_reuse,
              "resolved read-write cache policy did not reach Engine options");
    failures +=
        check(!to_request_options(request, defaults, semantics, false).execution.allow_prefix_reuse,
              "resolved disabled cache policy inherited external enablement");
    const ninfer::RequestOptions inherited_sampling =
        to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse)
                              .execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures += check(
        to_request_options(request, thinking_budget, semantics, thinking_budget.allow_prefix_reuse)
                .execution.thinking.budget == 37,
        "thinking-enabled request did not inherit the server budget");
    failures += check(
        to_request_options(request, answer_reserve, semantics, answer_reserve.allow_prefix_reuse)
                .execution.thinking.answer_reserve == 256,
        "thinking-enabled request did not inherit the answer reserve");
    request.enable_thinking = false;
    const auto non_thinking = resolve_prompt_semantics(request, thinking_budget);
    failures += check(
        to_request_options(request, answer_reserve, non_thinking, answer_reserve.allow_prefix_reuse)
                .execution.thinking.answer_reserve == 0,
        "non-thinking request inherited the answer reserve");
    failures += check(!non_thinking.reasoning_effort,
                      "disabled thinking retained an effective reasoning effort");
    failures += check(!to_request_options(request, thinking_budget, non_thinking,
                                          thinking_budget.allow_prefix_reuse)
                           .execution.thinking.budget,
                      "non-thinking request inherited the server thinking budget");
    request.enable_thinking.reset();
    request.reasoning_effort   = RequestedReasoningEffort::Low;
    const auto explicit_effort = resolve_prompt_semantics(request, defaults);
    failures += check(explicit_effort.reasoning_effort == ninfer::ReasoningEffort::Low &&
                          explicit_effort.enable_thinking == true,
                      "explicit reasoning effort did not remain the effective effort");
    request.reasoning_effort.reset();
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == true,
                      "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == false,
                      "request preserve-thinking override did not win");

    // Client effort vocabularies are wider than the efforts a template may accept: OpenAI and
    // Claude Code send 'high', pi sends 'minimal' and 'max'. Serving passes each through unchanged;
    // the compiled template renders an effort it rejects as its nearest accepted one.
    const auto resolved_effort = [&](RequestedReasoningEffort wire) {
        GenerationRequest aliased = GenerationRequest{};
        aliased.max_tokens        = 1;
        aliased.reasoning_effort  = wire;
        return resolve_prompt_semantics(aliased, defaults).reasoning_effort;
    };
    failures += check(
        resolved_effort(RequestedReasoningEffort::Minimal) == ninfer::ReasoningEffort::Minimal &&
            resolved_effort(RequestedReasoningEffort::Low) == ninfer::ReasoningEffort::Low &&
            resolved_effort(RequestedReasoningEffort::Medium) == ninfer::ReasoningEffort::Medium &&
            resolved_effort(RequestedReasoningEffort::High) == ninfer::ReasoningEffort::High &&
            resolved_effort(RequestedReasoningEffort::XHigh) == ninfer::ReasoningEffort::XHigh &&
            resolved_effort(RequestedReasoningEffort::Max) == ninfer::ReasoningEffort::Max &&
            resolved_effort(RequestedReasoningEffort::None) == ninfer::ReasoningEffort::None,
        "a requested effort did not reach the template unchanged");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--auto-prefix-grid") != std::string::npos,
              "serve help omits --auto-prefix-grid");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--auto-long-anchors") != std::string::npos,
              "serve help omits --auto-long-anchors");

    // --devices selects the ordered CUDA devices the model's pipeline stages run on. Only the shape
    // is parsed here; matching compute capability is the engine's to validate, because it needs real
    // devices.
    failures += check(parse({"ninfer-serve", "model.ninfer"}).devices.empty(),
                      "devices defaulted to a non-empty list");
    const ServeOptions one_device = parse({"ninfer-serve", "model.ninfer", "--devices", "3"});
    failures += check(one_device.devices.size() == 1 && one_device.devices[0] == 3,
                      "--devices with one entry did not reach serving options");
    const ServeOptions pair = parse({"ninfer-serve", "model.ninfer", "--devices", "1,2"});
    failures += check(pair.devices.size() == 2 && pair.devices[0] == 1 && pair.devices[1] == 2,
                      "--devices did not preserve the ordered pair");
    const ServeOptions triple = parse({"ninfer-serve", "model.ninfer", "--devices", "0,1,2"});
    failures += check(triple.devices.size() == 3 && triple.devices[2] == 2,
                      "--devices did not accept more than two stages");

    for (const auto& [value, why] : std::vector<std::pair<std::string, const char*>>{
             {"0,1,2,3,4,5,6,7,8", "more devices than a context holds"},
             {"", "an empty list"},
             {"1,", "a trailing comma"}}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--devices", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, why);
    }

    // "0,0" is deliberately permitted: it puts both ranks on one card so the split path can be
    // exercised on a single-GPU machine.
    const ServeOptions same_card = parse({"ninfer-serve", "model.ninfer", "--devices", "0,0"});
    failures += check(same_card.devices.size() == 2 && same_card.devices[0] == 0 &&
                           same_card.devices[1] == 0,
                      "--devices 0,0 was not accepted for single-card split coverage");

    // --stage-layers gives the layers per stage, one count per device.
    const ServeOptions staged =
        parse({"ninfer-serve", "model.ninfer", "--devices", "0,0", "--stage-layers", "20,44"});
    failures += check(staged.stage_layers == std::vector<std::uint32_t>({20, 44}),
                      "--stage-layers did not reach serving options");
    bool stage_layers_alone_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--stage-layers", "20,44"});
    } catch (const std::invalid_argument&) { stage_layers_alone_rejected = true; }
    failures += check(stage_layers_alone_rejected,
                      "--stage-layers without a multi-device split was accepted");
    bool zero_stage_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--devices", "0,0", "--stage-layers", "0,64"});
    } catch (const std::invalid_argument&) { zero_stage_rejected = true; }
    failures += check(zero_stage_rejected, "a stage with no layers was accepted");

    // --copies runs one Engine per device list. Each copy's options are parsed for its own devices:
    // an option that needs several falls away where the copy has one.
    const ServeOptions copies =
        parse({"ninfer-serve", "model.ninfer", "--copies", "0,1;2", "--tensor-parallel",
               "--max-concurrency", "4", "--prefix-cache-file", "cache.bin", "--port", "9000",
               "--expert-map", "experts.map"});
    failures += check(copies.copies == std::vector<std::string>{"0,1", "2"} && copies.port == 9000,
                      "--copies did not reach serving options");
    const ServeOptions copied_pair = copy_options(copies, 0);
    failures +=
        check(copied_pair.devices == std::vector<int>{0, 1} && copied_pair.tensor_parallel &&
                  copied_pair.copies.empty() && copied_pair.max_concurrency == 4 &&
                  copied_pair.context_cache.hybrid.persistent_file.filename() == "cache.bin" &&
                  copied_pair.hybrid_experts.map == "experts.map",
              "the first copy did not take its devices and the server's options");
    const ServeOptions copied_single = copy_options(copies, 1);
    failures += check(
        copied_single.devices == std::vector<int>{2} && !copied_single.tensor_parallel &&
            copied_single.max_concurrency == 4 &&
            copied_single.context_cache.hybrid.persistent_file.filename() == "cache.bin.copy2" &&
            copied_single.hybrid_experts.map == "experts.map.copy2",
        "a copy on one device kept an option that needs several, or the first one's file");
    for (const char* value : {"0", "0;", "0;0", "0,1;1", "0;a", ";1", ""}) {
        bool refused = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--copies", value});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a malformed --copies list was accepted");
    }
    for (const std::vector<std::string>& other :
         {std::vector<std::string>{"--device", "0"}, std::vector<std::string>{"--devices", "0"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer", "--copies", "0;1"};
        arguments.insert(arguments.end(), other.begin(), other.end());
        bool refused = false;
        try {
            (void)parse(arguments);
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "--copies was accepted beside another device option");
    }
    // --tensor-parallel shares every layer over the --devices, so it needs more than one.
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel"})
                          .tensor_parallel,
                      "--tensor-parallel did not reach serving options");
    failures += check(!pair.tensor_parallel, "tensor parallelism is not off by default");
    for (const std::vector<std::string>& devices :
         {std::vector<std::string>{}, std::vector<std::string>{"--devices", "1"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--tensor-parallel"};
        args.insert(args.end(), devices.begin(), devices.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--tensor-parallel without several devices was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                             "--tensor-split", "2,1"})
                              .tensor_split == std::vector<double>{2.0, 1.0},
                      "--tensor-split did not reach serving options");
    for (const std::vector<std::string>& split :
         {std::vector<std::string>{"--tensor-parallel", "--tensor-split", "1"},
          std::vector<std::string>{"--tensor-split", "1,1"},
          std::vector<std::string>{"--tensor-parallel", "--tensor-split", "-1,1"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer", "--devices", "0,1"};
        args.insert(args.end(), split.begin(), split.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a malformed or misplaced --tensor-split was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                             "--tensor-attention", "positions", "--invariant-attention"})
                              .tensor_attention == ninfer::TensorAttention::Positions,
                      "--tensor-attention did not reach serving options");
    {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--tensor-attention", "positions"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected,
                          "--tensor-attention positions without --tensor-parallel was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                             "--expert-placement", "hot"})
                              .expert_placement == ninfer::ExpertPlacement::Hot,
                      "--expert-placement did not reach serving options");
    {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--expert-placement", "hot"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-placement hot without --tensor-parallel was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                             "--tensor-parallel-transport", "peer-read"})
                              .tensor_parallel_transport ==
                          ninfer::TensorParallelTransport::PeerRead,
                      "--tensor-parallel-transport did not reach serving options");
    {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--tensor-parallel-transport", "host"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected,
                          "--tensor-parallel-transport without --tensor-parallel was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                             "--tensor-parallel-prompt-partials", "bf16"})
                              .tensor_parallel_prompt_partials ==
                          ninfer::TensorParallelPartials::Bf16,
                      "--tensor-parallel-prompt-partials did not reach serving options");
    failures +=
        check(parse({"ninfer-serve", "model.ninfer", "--devices", "0,1", "--tensor-parallel",
                     "--tensor-parallel-prompt-partials", "int8"})
                      .tensor_parallel_prompt_partials == ninfer::TensorParallelPartials::Int8,
              "--tensor-parallel-prompt-partials int8 did not reach serving options");
    {
        bool rejected = false;
        try {
            (void)parse(
                {"ninfer-serve", "model.ninfer", "--tensor-parallel-prompt-partials", "bf16"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected,
                          "--tensor-parallel-prompt-partials without --tensor-parallel was accepted");
    }

    failures += check(parse({"ninfer-serve", "model.ninfer", "--memory-plan"}).memory_plan &&
                          !parse({"ninfer-serve", "model.ninfer"}).memory_plan,
                      "--memory-plan did not reach serving options");
    for (const auto& several : {std::vector<std::string>{"--models-dir", "models"},
                                std::vector<std::string>{"model.ninfer", "--copies", "0;1"}}) {
        std::vector<std::string> args{"ninfer-serve", "--memory-plan"};
        args.insert(args.end(), several.begin(), several.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--memory-plan was accepted with several models or copies");
    }

    bool exclusive_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--device", "0", "--devices", "0,1"});
    } catch (const std::invalid_argument&) { exclusive_rejected = true; }
    failures += check(exclusive_rejected, "--device and --devices were accepted together");

    // Every option the parser accepts is described in the grouped help.
    const std::string serve_help = serve_usage_text("ninfer-serve");
    for (const std::string_view flag : {"--adaptive-mtp",
                                        "--admin-token",
                                        "--api-key",
                                        "--assistant-prefill",
                                        "--auto-long-anchors",
                                        "--auto-prefix-grid",
                                        "--auto-save-evicted",
                                        "--banned-script",
                                        "--branch-anchors",
                                        "--cache-tap-ladder",
                                        "--cache-tap-min-gap",
                                        "--cache-taps-per-request",
                                        "--chat-template",
                                        "--concurrent-prefill",
                                        "--context-cache-policy",
                                        "--context-cost-presets",
                                        "--cors",
                                        "--cuda-graph-allowance-mib",
                                        "--default-max-tokens",
                                        "--default-graft",
                                        "--default-reasoning-effort",
                                        "--default-thinking-budget",
                                        "--derive-session-keys",
                                        "--device",
                                        "--device-profile",
                                        "--device-profile-path",
                                        "--device-snapshot-slots",
                                        "--device-state-slots",
                                        "--devices",
                                        "--disk-kv-directstorage",
                                        "--disk-kv-gib",
                                        "--disk-kv-path",
                                        "--disk-kv-restore",
                                        "--draft-tokens",
                                        "--embedding-q4",
                                        "--embedding-q6",
                                        "--embedding-residency",
                                        "--fast-prefill-kernel",
                                        "--frequency-penalty",
                                        "--full-draft-head",
                                        "--gdn-state-fp16",
                                        "--gpu-clock-floor",
                                        "--graft",
                                        "--greedy",
                                        "--gumbel-sampling",
                                        "--host",
                                        "--host-cache-mib",
                                        "--host-cache-sharing",
                                        "--host-kv-mib",
                                        "--host-state-slots",
                                        "--kv-capacity",
                                        "--kv-dtype",
                                        "--kv-headroom-mib",
                                        "--kv-host-mib",
                                        "--kv-lease-growth",
                                        "--lenient-assistant-history",
                                        "--lenient-image-detail",
                                        "--lm-head-draft",
                                        "--lm-head-q4",
                                        "--lm-head-q6",
                                        "--log-colours",
                                        "--log-level",
                                        "--log-stats-interval-ms",
                                        "--log-stats-panel",
                                        "--long-anchor-spacing",
                                        "--lookup-draft-tokens",
                                        "--lookup-ngram",
                                        "--max-cache-markers-per-request",
                                        "--max-concurrency",
                                        "--max-context",
                                        "--max-long-anchors-per-continuation",
                                        "--max-pending-requests",
                                        "--max-private-continuations",
                                        "--max-request-mib",
                                        "--max-shared-prefixes",
                                        "--media-cache-mib",
                                        "--media-live-mib",
                                        "--media-preprocess-threads",
                                        "--media-urls",
                                        "--min-p",
                                        "--memory-plan",
                                        "--mlp-a8-decode",
                                        "--mtp-attention-window",
                                        "--model-id",
                                        "--mtp-experts-q4",
                                        "--ngram-archive-mib",
                                        "--ngram-draft-tokens",
                                        "--ngram-min-match",
                                        "--ngram-native-sessions",
                                        "--ngram-session-mib",
                                        "--no-cuda-graph",
                                        "--no-endpoint-anchors",
                                        "--no-prefill-a8",
                                        "--no-prefill-cublas-projections",
                                        "--no-prefix-reuse",
                                        "--no-structured-output-instruction",
                                        "--no-thinking",
                                        "--no-webui",
                                        "--pending-timeout-ms",
                                        "--peer-prefill-span-chunks",
                                        "--port",
                                        "--post-thinking",
                                        "--post-thinking-sampler",
                                        "--post-thinking-temperature",
                                        "--post-thinking-top-k",
                                        "--post-thinking-top-p",
                                        "--prefill-chunk",
                                        "--prefill-stall-budget-ms",
                                        "--prefill-cublas",
                                        "--prefix-cache-file",
                                        "--presence-penalty",
                                        "--preserve-thinking",
                                        "--progress-anchor-tokens",
                                        "--recency-eviction",
                                        "--recover-invariant-failures",
                                        "--release-diverged-checkpoints",
                                        "--request-log-jsonl",
                                        "--request-log-keep",
                                        "--request-log-max-mib",
                                        "--response-store-max-mib",
                                        "--response-store-max-records",
                                        "--rope-scaling-factor",
                                        "--rope-scaling-original-context",
                                        "--rope-yarn",
                                        "--rope-yarn-factor",
                                        "--seed",
                                        "--slot-save-path",
                                        "--spec",
                                        "--stage-layers",
                                        "--stats-port",
                                        "--strict-tools",
                                        "--structured-output",
                                        "--temperature",
                                        "--thinking-answer-reserve",
                                        "--thinking-budget-message",
                                        "--thorough-admission-search",
                                        "--top-k",
                                        "--top-p",
                                        "--unconstrained-response-format",
                                        "--usage-chunk-choice",
                                        "--decision-max-cot-share",
                                        "--decision-cot-window",
                                        "--use-alt-prefix-caching",
                                        "--use-original-prefix-caching",
                                        "--value-aware-demote",
                                        "--vision",
                                        "--vision-cpu",
                                        "--vision-adaptive-video",
                                        "--vision-max-merged",
                                        "--vision-offload",
                                        "--vision-residency",
                                        "--vram-headroom-mib",
                                        "--wddm-evictable-budget",
                                        "--webui-mcp-proxy",
                                        "--ui-config-file"}) {
        const std::string message = "serve help omits " + std::string(flag);
        failures += check(serve_help.find(flag) != std::string::npos, message.c_str());
    }
    for (const char* section :
         {"MODEL & CONTEXT", "PRECISION & KERNELS", "KV CACHE", "CONTEXT CACHE",
          "SPECULATIVE DECODING", "VISION", "SAMPLING & THINKING", "API BEHAVIOR",
          "NETWORK & LIMITS", "LOGGING"}) {
        failures +=
            check(serve_help.find(section) != std::string::npos, "serve help omits a category");
    }
    failures += check(serve_usage_text("ninfer-serve").find("--devices") != std::string::npos,
                      "serve help omits --devices");
    failures += check(serve_usage_text("ninfer-serve").find("--host-kv-mib") != std::string::npos,
                      "serve help omits context-cache capacities");
    failures += check(serve_usage_text("ninfer-serve")
                              .find("device-state=min(max-concurrency,8)") != std::string::npos,
                      "serve help omits context-cache defaults");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("ninfer-serve").find("--default-thinking-budget") !=
                          std::string::npos,
                      "serve help omits --default-thinking-budget");
    failures += check(serve_usage_text("ninfer-serve").find("--thinking-budget-message") !=
                          std::string::npos,
                      "serve help omits --thinking-budget-message");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures += check(serve_usage_text("ninfer-serve").find("--usage-chunk-choice") !=
                          std::string::npos,
                      "serve help omits --usage-chunk-choice");
    {
        const ServeOptions def_dec = parse({"ninfer-serve", "model.ninfer"});
        failures += check(!def_dec.decision_max_cot_share.has_value() &&
                              def_dec.decision_cot_window == 1000,
                          "decision CoT cap defaults did not match uncapped / window 1000");
        const ServeOptions capped =
            parse({"ninfer-serve", "model.ninfer", "--decision-max-cot-share", "0.2",
                   "--decision-cot-window", "250"});
        failures += check(capped.decision_max_cot_share.has_value() &&
                              std::abs(*capped.decision_max_cot_share - 0.2) < 1e-9 &&
                              capped.decision_cot_window == 250,
                          "--decision-max-cot-share / --decision-cot-window did not parse");
        const ServeOptions cleared =
            parse({"ninfer-serve", "model.ninfer", "--decision-max-cot-share", "0.2",
                   "--decision-max-cot-share", "off", "--decision-cot-window", "0"});
        failures += check(!cleared.decision_max_cot_share.has_value() &&
                              cleared.decision_cot_window == 0,
                          "--decision-max-cot-share off / --decision-cot-window 0 did not work");
        for (const char* bad : {"-0.1", "1.5", "nan", "abc"}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--decision-max-cot-share", bad});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "invalid --decision-max-cot-share was accepted");
        }
    }
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--log-stats-panel") != std::string::npos,
                      "serve help omits --log-stats-panel");
    failures += check(serve_usage_text("ninfer-serve").find("--log-level") != std::string::npos,
                      "serve help omits the log-level control");
    failures += check(serve_usage_text("ninfer-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--context-cost-presets") != std::string::npos,
              "serve help omits external context-cost presets");
    failures += check(serve_usage_text("ninfer-serve").find("metadata.name") != std::string::npos,
                      "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--use-original-prefix-caching", "--max-context",
               "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log",
                                       "--admin-token", "stop-secret"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures += check(logged.admin_token == "stop-secret",
                      "--admin-token did not reach the serving options");
    bool admin_token_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--admin-token", ""});
    } catch (const std::invalid_argument&) { admin_token_rejected = true; }
    failures += check(admin_token_rejected, "--admin-token was accepted empty");
    failures += check(logged.request_log_max_mib == 0 && logged.request_log_keep == 4,
                      "request log rotation was not off by default");
    const ServeOptions rotated =
        parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl", "requests.jsonl",
               "--request-log-max-mib", "64", "--request-log-keep", "2"});
    failures += check(rotated.request_log_max_mib == 64 && rotated.request_log_keep == 2,
                      "request log rotation options did not reach serving options");
    bool rotation_without_log_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--request-log-max-mib", "64"});
    } catch (const std::invalid_argument&) { rotation_without_log_rejected = true; }
    failures += check(rotation_without_log_rejected,
                      "--request-log-max-mib was accepted without a request log");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log" || argument == "stop-secret";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key or admin token");
    failures += check(redaction_present, "startup argv omitted the redaction marker");

    failures += check(!defaults.fast_prefill_kernel, "the fast prefill kernel must default off");
    failures += check(defaults.speculative.mtp_policy == ninfer::MtpDraftPolicy::Fixed &&
                          parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                 "5", "--adaptive-mtp"})
                                  .speculative.mtp_policy == ninfer::MtpDraftPolicy::Adaptive,
                      "--adaptive-mtp did not default off or was not preserved");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dspine", "--draft-model",
                             "drafter.ninfer", "--draft-tokens", "15", "--adaptive-mtp"})
                              .speculative.mtp_policy == ninfer::MtpDraftPolicy::Adaptive,
                      "--adaptive-mtp was refused with a masked drafter");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "dspark", "--draft-tokens",
                             "7", "--adaptive-mtp"})
                              .speculative.mtp_policy == ninfer::MtpDraftPolicy::Adaptive,
                      "--adaptive-mtp was refused with the DSpark drafter");
    bool adaptive_without_drafter_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--adaptive-mtp"});
    } catch (const std::invalid_argument&) { adaptive_without_drafter_rejected = true; }
    failures += check(adaptive_without_drafter_rejected,
                      "--adaptive-mtp was accepted without a drafter");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--fast-prefill-kernel"})
                          .fast_prefill_kernel,
                      "--fast-prefill-kernel was not preserved");
    failures += check(serve_usage_text("ninfer-serve").find("--fast-prefill-kernel") !=
                          std::string::npos,
                      "serve help omits --fast-prefill-kernel");

    const ServeOptions clock_floor =
        parse({"ninfer-serve", "model.ninfer", "--gpu-clock-floor", "1500"});
    failures += check(clock_floor.gpu_clock_floor_mhz == 1500 && defaults.gpu_clock_floor_mhz == 0,
                      "--gpu-clock-floor was not parsed, or is not off by default");
    for (const char* value : {"0", "5001", "fast"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--gpu-clock-floor", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--gpu-clock-floor accepted 0, 5001 or a word");
    }

    const ServeOptions graph_allowance =
        parse({"ninfer-serve", "model.ninfer", "--cuda-graph-allowance-mib", "512"});
    failures += check(graph_allowance.cuda_graph_allowance_mib == 512 &&
                          graph_allowance.cuda_graph_mode == ninfer::CudaGraphMode::Auto,
                      "--cuda-graph-allowance-mib did not preserve its value");
    failures += check(defaults.cuda_graph_allowance_mib == 0,
                      "omitted --cuda-graph-allowance-mib must keep the computed allowance");
    failures += check(defaults.cuda_graph_mode == ninfer::CudaGraphMode::Auto &&
                          parse({"ninfer-serve", "model.ninfer", "--cuda-graph"}).cuda_graph_mode ==
                              ninfer::CudaGraphMode::On &&
                          parse({"ninfer-serve", "model.ninfer", "--no-cuda-graph"})
                                  .cuda_graph_mode == ninfer::CudaGraphMode::Off,
                      "--cuda-graph and --no-cuda-graph must force graphs on and off, and their "
                      "absence leave the choice to the Engine");
    failures += check(serve_usage_text("ninfer-serve").find("--cuda-graph-allowance-mib") !=
                          std::string::npos,
                      "serve help omits --cuda-graph-allowance-mib");
    for (const auto& extra : std::vector<std::vector<std::string>>{
             {"--no-cuda-graph", "--cuda-graph-allowance-mib", "512"},
             {"--cuda-graph-allowance-mib", "18446744073709551615"},
             {"--cuda-graph-allowance-mib", "not-a-number"}}) {
        std::vector<std::string> args{"ninfer-serve", "model.ninfer"};
        args.insert(args.end(), extra.begin(), extra.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid --cuda-graph-allowance-mib contract admitted");
    }

    if (failures == 0) { std::cout << "ok\n"; }

    {
        const ServeOptions overlay =
            parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "overlay",
                   "--vision-max-merged", "12288"});
        failures += check(overlay.vision_residency == ninfer::VisionResidency::Overlay,
                          "--vision-residency overlay did not select overlay residency");
        const auto adaptive =
            parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-adaptive-video"});
        const auto encoded_again =
            parse({"ninfer-serve", "model.ninfer", "--vision", "--no-vision-embedding-cache"});
        failures += check(overlay.vision_embedding_cache &&
                              make_engine_options(overlay).vision_embedding_cache &&
                              !encoded_again.vision_embedding_cache &&
                              !make_engine_options(encoded_again).vision_embedding_cache,
                          "Vision keeps its embeddings unless told not to");
        failures += check(adaptive.vision_adaptive_video && !overlay.vision_adaptive_video,
                          "adaptive video must be explicit opt-in");
        failures += check(overlay.vision_max_merged_tokens == 12288U,
                          "--vision-max-merged did not set the merged-token budget");
        const ServeOptions resident = parse({"ninfer-serve", "model.ninfer", "--vision"});
        failures += check(resident.vision_residency == ninfer::VisionResidency::Auto,
                          "vision residency does not default to auto");
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "resident"})
                    .vision_residency == ninfer::VisionResidency::Resident,
            "--vision-residency resident did not select resident residency");
        failures += check(resident.vision_max_merged_tokens == 16384U,
                          "vision merged-token budget does not default to the item maximum");
        bool overlay_without_vision_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision-residency", "overlay"});
        } catch (const std::invalid_argument&) { overlay_without_vision_rejected = true; }
        failures += check(overlay_without_vision_rejected,
                          "--vision-residency overlay without --vision was accepted");
        bool small_budget_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-max-merged", "32"});
        } catch (const std::invalid_argument&) { small_budget_rejected = true; }
        failures += check(small_budget_rejected, "--vision-max-merged 32 was accepted");
        bool unknown_mode_rejected = false;
        try {
            (void)parse(
                {"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "sometimes"});
        } catch (const std::invalid_argument&) { unknown_mode_rejected = true; }
        failures += check(unknown_mode_rejected, "--vision-residency sometimes was accepted");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-offload",
                                 "on"})
                                  .vision_residency == ninfer::VisionResidency::Overlay,
                          "--vision-offload on is not an alias of overlay residency");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-residency",
                                 "overlay", "--vision-offload", "off"})
                                  .vision_residency == ninfer::VisionResidency::Resident,
                          "--vision-offload off is not an alias of resident residency");
        bool offload_mode_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-offload", "yes"});
        } catch (const std::invalid_argument&) { offload_mode_rejected = true; }
        failures += check(offload_mode_rejected, "--vision-offload yes was accepted");
        const ServeOptions cpu =
            parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-residency", "cpu"});
        failures += check(cpu.vision_residency == ninfer::VisionResidency::Cpu &&
                              cpu.vision_max_merged_tokens == 256U,
                          "--vision-residency cpu did not select CPU residency at 256 tokens");
        const ServeOptions cpu_alias =
            parse({"ninfer-serve", "model.ninfer", "--vision-cpu", "--vision-max-merged", "1024"});
        failures += check(cpu_alias.enable_vision &&
                              cpu_alias.vision_residency == ninfer::VisionResidency::Cpu &&
                              cpu_alias.vision_max_merged_tokens == 1024U,
                          "--vision-cpu is not --vision with CPU residency, or it overrode an "
                          "explicit --vision-max-merged");
        bool cpu_without_vision_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision-residency", "cpu"});
        } catch (const std::invalid_argument&) { cpu_without_vision_rejected = true; }
        failures += check(cpu_without_vision_rejected,
                          "--vision-residency cpu without --vision was accepted");
        failures += check(ninfer::EngineOptions{}.concurrent_prefill &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer"}))
                                  .concurrent_prefill &&
                              !make_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                         "--no-concurrent-prefill"}))
                                   .concurrent_prefill &&
                              make_engine_options(parse({"ninfer-serve", "model.ninfer",
                                                        "--concurrent-prefill"}))
                                  .concurrent_prefill,
                          "concurrent prefill must default to on and respect both switches");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--recover-invariant-failures"})
                                  .recover_invariant_failures &&
                              !parse({"ninfer-serve", "model.ninfer"}).recover_invariant_failures,
                          "--recover-invariant-failures was not an off-by-default switch");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--thorough-admission-search"})
                                  .context_cache.thorough_admission_search &&
                              !parse({"ninfer-serve", "model.ninfer"})
                                   .context_cache.thorough_admission_search,
                          "--thorough-admission-search was not an off-by-default switch");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--recency-eviction"})
                          .context_cache.recency_eviction &&
                      !parse({"ninfer-serve", "model.ninfer"}).context_cache.recency_eviction,
                  "--recency-eviction was not an off-by-default switch");
        failures += check(
            parse({"ninfer-serve", "model.ninfer", "--stats-port", "8081"}).stats_port == 8081 &&
                parse({"ninfer-serve", "model.ninfer"}).stats_port == 0,
            "--stats-port was not an off-by-default port");
        for (const char* stats_port : {"8080", "65536"}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--stats-port", stats_port});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--stats-port accepted the main port or an invalid port");
        }
        {
            const ServeOptions interpolated =
                parse({"ninfer-serve", "model.ninfer", "--rope-scaling-factor", "2.5",
                       "--rope-scaling-original-context", "131072"});
            failures += check(interpolated.rope_scaling_factor == 2.5F &&
                                  interpolated.rope_scaling_original_context == 131072U,
                              "--rope-scaling-factor/--rope-scaling-original-context not parsed");
            const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
            failures += check(defaults.rope_scaling_factor == 1.0F &&
                                  defaults.rope_scaling_original_context == 0U,
                              "position interpolation is not off by default");
            for (const char* bad : {"0.5", "33", "nan"}) {
                bool rejected = false;
                try {
                    (void)parse({"ninfer-serve", "model.ninfer", "--rope-scaling-factor", bad});
                } catch (const std::invalid_argument&) { rejected = true; }
                const std::string message = std::string("--rope-scaling-factor accepted ") + bad;
                failures += check(rejected, message.c_str());
            }
        }
        {
            failures += check(
                parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                       "--mtp-attention-window", "4096"})
                            .speculative.mtp_attention_window == 4096 &&
                    !parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3"})
                         .speculative.mtp_attention_window &&
                    !parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                            "--mtp-attention-window", "auto"})
                         .speculative.mtp_attention_window &&
                    parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3",
                           "--mtp-attention-window", "0"})
                            .speculative.mtp_attention_window == 0U &&
                    parse({"ninfer-serve", "model.ninfer", "--mtp-attention-window", "0"})
                            .speculative.mtp_attention_window == 0U,
                "--mtp-attention-window did not take auto (the default), 0 or a width");
            for (const std::vector<std::string>& bad :
                 {std::vector<std::string>{"--mtp-attention-window", "4096"},
                  std::vector<std::string>{"--spec", "mtp", "--draft-tokens", "5",
                                           "--mtp-attention-window", "5"},
                  std::vector<std::string>{"--spec", "dflash2", "--draft-tokens", "5",
                                           "--mtp-attention-window", "4096"}}) {
                std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
                arguments.insert(arguments.end(), bad.begin(), bad.end());
                bool rejected = false;
                try {
                    (void)parse(std::move(arguments));
                } catch (const std::invalid_argument&) { rejected = true; }
                failures += check(rejected, "an invalid --mtp-attention-window was accepted");
            }
        }
        {
            failures += check(parse({"ninfer-serve", "model.ninfer", "--derive-session-keys"})
                                      .derive_session_keys &&
                                  !parse({"ninfer-serve", "model.ninfer"}).derive_session_keys,
                              "--derive-session-keys was not an off-by-default switch");
            bool rejected = false;
            try {
                (void)parse(
                    {"ninfer-serve", "model.ninfer", "--no-prefix-reuse", "--derive-session-keys"});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--derive-session-keys accepted without prefix reuse");

            const auto turn = [](ninfer::ChatRole role, std::string text) {
                ChatTurn out;
                out.role = role;
                ContentPart part;
                part.text = std::move(text);
                out.content.push_back(std::move(part));
                return out;
            };
            GenerationRequest first;
            first.messages          = {turn(ninfer::ChatRole::System, "be brief"),
                                       turn(ninfer::ChatRole::User, "hello")};
            GenerationRequest later = first;
            later.messages.push_back(turn(ninfer::ChatRole::Assistant, "hi"));
            later.messages.push_back(turn(ninfer::ChatRole::User, "and more"));
            GenerationRequest other = first;
            other.messages[1]       = turn(ninfer::ChatRole::User, "goodbye");
            GenerationRequest image = first;
            ContentPart picture;
            picture.kind = ContentKind::Image;
            image.messages[1].content.push_back(picture);
            const auto key = derived_session_key(first);
            failures +=
                check(key && key->size() == 19 && key->starts_with("cs-") &&
                          derived_session_key(later) == key && derived_session_key(image) == key &&
                          derived_session_key(other) != key,
                      "a derived session key is not stable per conversation");
            GenerationRequest silent;
            silent.messages = {turn(ninfer::ChatRole::System, "be brief"),
                               turn(ninfer::ChatRole::User, "")};
            failures += check(!derived_session_key(silent),
                              "a conversation without user text got a derived session key");
        }
        {
            failures += check(!parse({"ninfer-serve", "model.ninfer"}).post_thinking_overrides,
                              "post-thinking sampling is not off by default");
            const ServeOptions preset = parse({"ninfer-serve", "model.ninfer", "--post-thinking"});
            failures += check(preset.post_thinking_overrides &&
                                  !preset.post_thinking_overrides->temperature &&
                                  !preset.post_thinking_overrides->top_k,
                              "--post-thinking did not select the bare preset");
            const ServeOptions fields =
                parse({"ninfer-serve", "model.ninfer", "--post-thinking-temperature", "0.3",
                       "--post-thinking-sampler", "top_p=0.9,top_k=10,presence=1.5"});
            failures += check(fields.post_thinking_overrides &&
                                  fields.post_thinking_overrides->temperature == 0.3F &&
                                  fields.post_thinking_overrides->top_p == 0.9F &&
                                  fields.post_thinking_overrides->top_k == 10 &&
                                  fields.post_thinking_overrides->presence_penalty == 1.5F &&
                                  !fields.post_thinking_overrides->min_p,
                              "--post-thinking-* fields were not parsed");
            for (const std::vector<std::string>& bad :
                 {std::vector<std::string>{"--post-thinking-temperature", "-0.5"},
                  std::vector<std::string>{"--post-thinking-top-k", "65"},
                  std::vector<std::string>{"--post-thinking-sampler", "temp"},
                  std::vector<std::string>{"--post-thinking-sampler", "seed=1"},
                  std::vector<std::string>{"--post-thinking-sampler", "top_p=nan"}}) {
                bool rejected = false;
                try {
                    (void)parse({"ninfer-serve", "model.ninfer", bad[0].c_str(), bad[1].c_str()});
                } catch (const std::invalid_argument&) { rejected = true; }
                const std::string message = "accepted " + bad[0] + " " + bad[1];
                failures += check(rejected, message.c_str());
            }
        }
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--value-aware-demote"})
                          .context_cache.value_aware_demote &&
                      !parse({"ninfer-serve", "model.ninfer"}).context_cache.value_aware_demote,
                  "--value-aware-demote was not an off-by-default switch");
        failures +=
            check(parse({"ninfer-serve", "model.ninfer", "--kv-lease-growth"})
                          .context_cache.kv_lease_growth == std::optional<bool>(true) &&
                      parse({"ninfer-serve", "model.ninfer", "--no-kv-lease-growth"})
                              .context_cache.kv_lease_growth == std::optional<bool>(false) &&
                      !parse({"ninfer-serve", "model.ninfer"}).context_cache.kv_lease_growth,
                  "--kv-lease-growth did not leave its default to the Engine");
        failures += check(!parse({"ninfer-serve", "model.ninfer"}).log_colours &&
                              parse({"ninfer-serve", "model.ninfer", "--log-colours", "on"})
                                      .log_colours == true &&
                              parse({"ninfer-serve", "model.ninfer", "--log-colours", "off"})
                                      .log_colours == false,
                          "--log-colours was not an unset-by-default on|off switch");
        bool bad_colours_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--log-colours", "auto"});
        } catch (const std::invalid_argument&) { bad_colours_rejected = true; }
        failures += check(bad_colours_rejected, "--log-colours accepted a value other than on|off");
        const ServeOptions automatic_anchors =
            parse({"ninfer-serve", "model.ninfer", "--auto-long-anchors", "--long-anchor-spacing",
                   "4096"});
        failures +=
            check(!parse({"ninfer-serve", "model.ninfer"}).context_cache.automatic_long_anchors &&
                      parse({"ninfer-serve", "model.ninfer"})
                              .context_cache.long_anchor_min_spacing_tokens == 1024U &&
                      automatic_anchors.context_cache.automatic_long_anchors &&
                      automatic_anchors.context_cache.long_anchor_min_spacing_tokens == 4096U &&
                      parse({"ninfer-serve", "model.ninfer", "--auto-long-anchors",
                             "--long-anchor-spacing", "0"})
                              .context_cache.long_anchor_min_spacing_tokens == 0U,
                  "--auto-long-anchors was not an off-by-default switch carrying its spacing");
        failures += check(!parse({"ninfer-serve", "model.ninfer"}).context_cache.branch_anchors &&
                              parse({"ninfer-serve", "model.ninfer", "--branch-anchors"})
                                  .context_cache.branch_anchors,
                          "--branch-anchors was not an off-by-default switch");
        failures += check(parse({"ninfer-serve", "model.ninfer"}).context_cache.endpoint_anchors &&
                              !parse({"ninfer-serve", "model.ninfer", "--no-endpoint-anchors"})
                                   .context_cache.endpoint_anchors,
                          "--no-endpoint-anchors did not turn the default endpoint anchors off");
        failures += check(
            parse({"ninfer-serve", "model.ninfer"}).context_cache.progress_anchor_tokens == 16384 &&
                parse({"ninfer-serve", "model.ninfer", "--progress-anchor-tokens", "0"})
                        .context_cache.progress_anchor_tokens == 0 &&
                parse({"ninfer-serve", "model.ninfer", "--progress-anchor-tokens", "256"})
                        .context_cache.progress_anchor_tokens == 256,
            "--progress-anchor-tokens did not set the stride or its default");
        bool fine_stride_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--progress-anchor-tokens", "255"});
        } catch (const std::invalid_argument&) { fine_stride_rejected = true; }
        failures +=
            check(fine_stride_rejected, "a progress-anchor stride below 256 tokens was accepted");
        bool spacing_without_anchors_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--long-anchor-spacing", "512"});
        } catch (const std::invalid_argument&) { spacing_without_anchors_rejected = true; }
        failures += check(spacing_without_anchors_rejected,
                          "--long-anchor-spacing was accepted without --auto-long-anchors");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--assistant-prefill"}).assistant_prefill &&
                              !parse({"ninfer-serve", "model.ninfer"}).assistant_prefill,
                          "--assistant-prefill was not an off-by-default switch");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--unconstrained-response-format"})
                              .unconstrained_response_format,
                          "--unconstrained-response-format was not preserved");
        bool unconstrained_with_structured_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--structured-output",
                         "--unconstrained-response-format"});
        } catch (const std::invalid_argument&) { unconstrained_with_structured_rejected = true; }
        failures += check(unconstrained_with_structured_rejected,
                          "--unconstrained-response-format was accepted with --structured-output");
        failures += check(parse({"ninfer-serve", "model.ninfer", "--structured-output",
                                 "--banned-script", "cjk", "--banned-script", "Cyrl"})
                                  .banned_scripts ==
                              std::vector<std::string>{"Bopomofo", "Cyrillic", "Han", "Hangul",
                                                       "Hiragana", "Katakana"},
                          "--banned-script was not normalized");
        for (const std::vector<std::string>& refused :
             {std::vector<std::string>{"ninfer-serve", "model.ninfer", "--banned-script", "Han"},
              std::vector<std::string>{"ninfer-serve", "model.ninfer", "--structured-output",
                                       "--banned-script", "Common"}}) {
            bool rejected = false;
            try {
                (void)parse(refused);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--banned-script accepted without --structured-output "
                                        "or with Common");
        }
        failures += check(parse({"ninfer-serve", "model.ninfer", "--structured-output"})
                                  .structured_output_instruction &&
                              !parse({"ninfer-serve", "model.ninfer", "--structured-output",
                                      "--no-structured-output-instruction"})
                                   .structured_output_instruction,
                          "--no-structured-output-instruction was not an on-by-default switch");
        bool strict_without_grammar_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--strict-tools", "all"});
        } catch (const std::invalid_argument&) { strict_without_grammar_rejected = true; }
        bool unknown_strictness_rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--structured-output", "--strict-tools",
                         "some"});
        } catch (const std::invalid_argument&) { unknown_strictness_rejected = true; }
        const auto strictness = [&](const char* mode) {
            return parse({"ninfer-serve", "model.ninfer", "--structured-output", "--strict-tools",
                          mode})
                .strict_tools;
        };
        failures += check(strict_without_grammar_rejected && unknown_strictness_rejected &&
                              strictness("unset") == ninfer::StrictTools::Unset &&
                              strictness("all") == ninfer::StrictTools::All &&
                              strictness("off") == ninfer::StrictTools::Declared &&
                              parse({"ninfer-serve", "model.ninfer", "--structured-output"})
                                      .strict_tools == ninfer::StrictTools::Declared,
                          "--strict-tools is off by default, takes off, unset or all, and needs "
                          "--structured-output");
        const ServeOptions headroom = parse({"ninfer-serve", "model.ninfer", "--kv-capacity",
                                             "auto", "--vram-headroom-mib", "512"});
        failures += check(headroom.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                              headroom.kv_capacity.automatic_headroom_bytes == (512ULL << 20),
                          "--vram-headroom-mib is not an alias of --kv-headroom-mib");
    }

    {
        const ServeOptions grafted = parse({"ninfer-serve", "model.ninfer", "--graft",
                                            "product=C:/grafts/p.bin", "--graft", "b=b.bin"});
        failures += check(grafted.grafts.size() == 2 && grafted.grafts[0].name == "product" &&
                              grafted.grafts[0].path == "C:/grafts/p.bin" &&
                              grafted.grafts[1].name == "b",
                          "--graft NAME=PATH was not parsed in order");
        for (const char* malformed : {"product", "=p.bin", "product="}) {
            bool rejected = false;
            try {
                (void)parse({"ninfer-serve", "model.ninfer", "--graft", malformed});
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "malformed --graft was accepted");
        }

        GenerationRequest graft_request;
        graft_request.max_tokens = 1;
        graft_request.graft      = "product";
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft == "product" &&
                              to_prompt_input(graft_request,
                                              resolve_prompt_semantics(graft_request, grafted), {})
                                      .options.graft == "product",
                          "a loaded graft did not reach the Engine prompt options");
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(graft_request, defaults);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_graft",
                          "a graft the server did not load was not rejected");
        graft_request.graft.reset();
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft.empty(),
                          "a request without a graft selected one with no default configured");
        graft_request.graft = "";
        failures += check(resolve_prompt_semantics(graft_request, grafted).graft.empty(),
                          "an empty graft selected one");
    }

    {
        const ServeOptions with_default =
            parse({"ninfer-serve", "model.ninfer", "--default-graft", "b", "--graft",
                   "product=p.bin", "--graft", "b=b.bin"});
        failures += check(with_default.default_graft == "b",
                          "--default-graft was not parsed independent of --graft order");

        GenerationRequest request;
        request.max_tokens = 1;
        failures += check(resolve_prompt_semantics(request, with_default).graft == "b",
                          "a request without a graft did not take the server default");
        request.graft = std::string{};
        failures += check(resolve_prompt_semantics(request, with_default).graft.empty(),
                          "an empty graft did not opt out of the server default");
        request.graft = "product";
        failures += check(resolve_prompt_semantics(request, with_default).graft == "product",
                          "an explicit graft did not override the server default");
        request.graft = "missing";
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(request, with_default);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_graft",
                          "an unknown explicit graft was accepted under a server default");

        for (const std::vector<std::string>& invalid : {
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--default-graft", "b"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", "b"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--graft", "a=a.bin",
                                          "--default-graft", ""}}) {
            bool rejected = false;
            try {
                (void)parse(invalid);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "--default-graft naming no loaded graft was accepted");
        }
    }

    {
        // llama.cpp's adapter and control vector flags; FNAME:SCALE splits at the last colon.
        const ServeOptions steered =
            parse({"ninfer-serve", "model.ninfer", "--lora", "a.gguf,b.gguf", "--lora-scaled",
                   "C:/adapters/c.gguf:0.5", "--control-vector", "v.gguf",
                   "--control-vector-scaled", "w.gguf:-1.5,x.gguf:2",
                   "--control-vector-layer-range", "2", "10"});
        const auto& flags = steered.steering;
        failures += check(flags.lora_adapters.size() == 3 &&
                              flags.lora_adapters[1].path == "b.gguf" &&
                              flags.lora_adapters[1].scale == 1.0F &&
                              flags.lora_adapters[2].path == "C:/adapters/c.gguf" &&
                              flags.lora_adapters[2].scale == 0.5F &&
                              !flags.lora_init_without_apply,
                          "--lora and --lora-scaled were not parsed in order");
        failures += check(flags.control_vectors.size() == 3 &&
                              flags.control_vectors[0].scale == 1.0F &&
                              flags.control_vectors[1].path == "w.gguf" &&
                              flags.control_vectors[1].scale == -1.5F &&
                              flags.control_vectors[2].scale == 2.0F &&
                              flags.control_vector_layers &&
                              flags.control_vector_layers->first == 2 &&
                              flags.control_vector_layers->last == 10,
                          "the control vector flags were not parsed");
        ninfer::EngineOptions engine;
        parse({"ninfer-serve", "model.ninfer", "--lora-scaled", "a.gguf:0.5",
               "--lora-init-without-apply"})
            .steering.apply(engine);
        failures += check(engine.lora_adapters.size() == 1 &&
                              engine.lora_adapters[0].scale == 0.0F,
                          "--lora-init-without-apply did not start the adapters at scale 0");
        for (const std::vector<std::string>& invalid : {
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora-scaled",
                                          "a.gguf"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora-scaled",
                                          "a.gguf:x"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer", "--lora", "a.gguf,"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer",
                                          "--control-vector-layer-range", "0", "3"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer",
                                          "--control-vector-layer-range", "5", "3"},
                 std::vector<std::string>{"ninfer-serve", "model.ninfer",
                                          "--control-vector-layer-range", "5"}}) {
            bool rejected = false;
            try {
                (void)parse(invalid);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "malformed steering flags were accepted");
        }

        GenerationRequest request;
        request.max_tokens = 1;
        request.lora = std::vector<ninfer::LoraScale>{{.id = 2, .scale = 0.25F}};
        const auto semantics = resolve_prompt_semantics(request, steered);
        const auto forwarded = to_prompt_input(request, semantics, {}).options.lora;
        failures += check(semantics.lora && semantics.lora->front().id == 2 && forwarded &&
                              forwarded->size() == 1 && forwarded->front().id == 2 &&
                              forwarded->front().scale == 0.25F,
                          "a request's lora scales did not reach the Engine prompt options");
        request.lora = std::vector<ninfer::LoraScale>{{.id = 3, .scale = 1.0F}};
        std::string unknown_code;
        try {
            (void)resolve_prompt_semantics(request, steered);
        } catch (const ApiException& error) { unknown_code = error.error().code; }
        failures += check(unknown_code == "unknown_lora_adapter",
                          "a lora id past the loaded adapters was accepted");
        request.lora = std::vector<ninfer::LoraScale>{};
        failures += check(resolve_prompt_semantics(request, defaults).lora->empty(),
                          "an empty lora list was refused on a server without adapters");
    }
    failures += launch_configuration_tests();

    return failures == 0 ? 0 : 1;
}
