#pragma once

#include "ninfer/base.h"
#include "ninfer/engine_options.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/model_enums.h"
#include "ninfer/request.h"
#include "product/launch_config/launch_config.h"
#include "product/logging/logging.h"
#include "product/prompt_route_options.h"
#include "product/steering_options.h"
#include "serve/request.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

struct ServeOptions {
    // Set only when a valid requested copy width was reduced for concurrent execution.
    std::optional<std::uint32_t> requested_ngram_draft_tokens;
    bool help_requested = false;
    bool version_requested = false;
    // `<VERSION>+<build id>` of this binary, set by ninfer-serve from its build stamp (not a flag):
    // GET /health, the X-NInfer-Version header, /props build_info and the server_start record.
    std::string build_version;
    // The CUDA compiler release and architectures of this binary (`nvcc 13.4.92, 86`), from the
    // same stamp: ninfer-serve --version, the startup log and /props build_info.
    std::string build_toolchain;
    std::string artifact_path;
    std::filesystem::path chat_template_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    // --stats-port: also serve /health, /stats, /v1/load and /metrics on this port with one
    // worker of their own (0 = off).
    int stats_port = 0;
    std::string api_key;                          // empty => no auth
    // --admin-token: the credential of the admin routes, of which POST /shutdown -- the HTTP form
    // of the Ctrl+Break graceful stop (listener close, requests cancelled, prefix cache saved,
    // exit) -- is the first. A request must carry the token as a bearer or x-api-key.
    // Empty => no admin route is registered.
    std::string admin_token;
    std::optional<std::string> model_id_override; // unset => artifact metadata.name
    std::string request_log_jsonl;                // empty => structured request logging disabled
    // --request-log-max-mib: rotate the request log at this size (0 keeps one unbounded file),
    // keeping --request-log-keep rotated copies.
    std::uint32_t request_log_max_mib  = 0;
    std::uint32_t request_log_keep     = 4;
    std::uint32_t max_context          = 8192;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(8192);
    KvmemOptions kvmem;
    std::optional<std::size_t> kv_headroom_mib;
    KvHostTier kv_host_tier;           // --kv-host-mib
    std::uint32_t max_concurrency      = 1;
    // --max-concurrency auto: max_concurrency is the most requests, and the Engine lowers it to
    // the most that fit (EngineOptions::max_concurrency_auto).
    bool max_concurrency_auto          = false;
    // Default max(16, max_concurrency) unless --max-pending-requests gives it.
    std::uint32_t max_pending_requests = 16;
    bool max_pending_requests_given    = false;
    // Admission waits behind the active set, so the deadline has to cover the generation
    // time of the requests ahead in the FIFO. One 1K-token response already runs past 15 s
    // at C1 on an RTX 3090, and a 6.5K-token one past 100 s; a 30 s deadline expired those
    // callers before they were ever admitted.
    std::uint32_t pending_timeout_ms   = 600000;
    std::uint32_t prefill_chunk        = 0; // 0: the Engine's automatic chunk
    std::uint32_t decode_rounds_per_prefill = 0;
    std::uint32_t peer_prefill_span_chunks  = 0;
    std::uint32_t prefill_stall_budget_ms   = 0;
    // `--prefill-stall-budget-ms round`; unset follows the request count (EngineOptions).
    std::optional<bool> prefill_stall_round_budget;
    bool fast_prefill_kernel           = false;
    std::filesystem::path context_cost_presets;
    std::string device_profile = "auto";
    std::filesystem::path device_profile_path;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    // --media-urls: the largest media URL a request may make the server fetch; 0 refuses URLs.
    std::size_t media_url_max_bytes        = 0;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    // Ordered CUDA devices, one pipeline stage each: primary first, also holding the embedding,
    // head and round state. Empty keeps the single-device route selected by `device`. Mutually
    // exclusive with --device.
    std::vector<int> devices;
    // --copies: the device list of each copy of the model, one Engine per entry behind the one
    // name (copy_options gives each its options). Empty runs one Engine on `device` or `devices`.
    std::vector<std::string> copies;
    // Layers per stage, one count per entry of `devices`. Empty lets the engine choose.
    std::vector<std::uint32_t> stage_layers;
    // The `devices` share every layer instead (tensor parallelism).
    bool tensor_parallel = false;
    // The relative size of each device's tensor-parallel share. Empty lets the engine choose.
    std::vector<double> tensor_split;
    TensorAttention tensor_attention = TensorAttention::Heads;
    ExpertPlacement expert_placement = ExpertPlacement::Contiguous;
    TensorParallelTransport tensor_parallel_transport = TensorParallelTransport::Auto;
    TensorParallelPartials tensor_parallel_prompt_partials = TensorParallelPartials::Fp32;
    bool invariant_attention         = false;
    // Qwen3.8-Flash-Next: where the expert banks live, and where its n-gram table comes from.
    ExpertResidency expert_residency = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_cache_bytes;
    HybridExpertOptions hybrid_experts;
    NgramTableOptions ngram_table;
    // Inkling 2 full-attention KV pool. Zero retains the per-sequence layout.
    std::uint32_t kv_page_budget_mib = 0;
    bool muse_kv_host_vmm = false; // Muse Glimmer: --kv-host-vmm
    QsaIndexerDtype qsa_indexer_dtype = QsaIndexerDtype::Fp32; // Flash-Next: --qsa-indexer-dtype
    std::optional<std::uint32_t> kv_resident_positions; // Flash-Next: --kv-resident
    KvCacheStorage kv_cache                = KvCacheStorage::BFloat16;
    // --mtp-kv-dtype: the MTP layer's own cache, BF16 by default.
    KvCacheStorage mtp_kv_storage          = KvCacheStorage::Fp8E4M3Row256;
    bool kv_cache_automatic                = false; // no --kv-dtype (EngineOptions::kv_cache_automatic)
    LoopKvCache loop_kv                    = LoopKvCache::PerPass; // Inkling 2: --loop-kv
    LoopDepthOptions loop_depth; // --loop-adapter, --loop-passes, --loop-cd-omega, --loop-cd-ref
    SpeculativeOptions speculative;
    bool ngram_native_sessions = false;
    ContextCacheOptions context_cache;
    // The option that named the hybrid prefix cache (--use-alt-prefix-caching or one of its
    // settings, --prefix-cache-file only when no other does); empty when it is the default. A
    // family without the hybrid cache refuses it, except --prefix-cache-file in the families with
    // an Engine core of their own, which save their own cache to it.
    std::string hybrid_cache_flag;
    // The option that selected the checkpoint catalog beside --prefix-cache-file, which only the
    // families with an Engine core of their own then accept.
    std::string catalog_cache_flag;
    bool enable_vision      = false;
    VisionResidency vision_residency            = VisionResidency::Auto;
    std::uint32_t vision_max_merged_tokens = 16384;
    bool vision_adaptive_video                  = false;
    bool vision_embedding_cache                 = true;
    // --solospec-adapter DIR: a SoloSpec draft adapter's directory; empty for none.
    std::filesystem::path solospec_adapter;
    CudaGraphMode cuda_graph_mode = CudaGraphMode::Auto;
    std::uint32_t gpu_clock_floor_mhz = 0;
    // --memory-plan: report what the start would take and exit (EngineOptions::memory_plan).
    bool memory_plan = false;
    bool lm_head_q4         = false;
    bool lm_head_q6         = false;
    bool embedding_q4       = false;
    bool embedding_q6       = false;
    EmbeddingResidency embedding_residency = EmbeddingResidency::Auto;
    bool mtp_experts_q4     = false;
    bool gdn_state_fp16     = false;
    bool rope_yarn          = false;
    float rope_yarn_factor  = 1.0F;
    float rope_scaling_factor                   = 1.0F;
    std::uint32_t rope_scaling_original_context = 0;
    bool wddm_evictable_budget = false;
    CudaMemoryPolicy cuda_memory_policy = CudaMemoryPolicy::DriverDefault;
    std::size_t cuda_vram_reserve_bytes = 64ULL << 20;
    std::size_t cuda_memory_probe_step_bytes = 128ULL << 20;
    // --model-suspend and its options: the residency API (suspend, resume) over fixed-address
    // device memory.
    ModelSuspendOptions suspend;
    // Router mode: no artifact argument; --models-dir and/or --models-preset name the models, which
    // load on demand. Every other option on the command line applies to each model.
    std::optional<std::filesystem::path> models_dir;
    std::optional<std::filesystem::path> models_preset;
    std::uint32_t models_max = 1;
    bool models_autoload     = true;
    // Seconds a model may sit idle before it is put to sleep (needs --model-suspend) or unloaded;
    // zero keeps it loaded. Both modes.
    std::uint32_t sleep_idle_seconds  = 0;
    std::uint32_t unload_idle_seconds = 0;
    // Router: seconds a request waits for room before the least recently used busy model stops
    // taking requests and makes way once its own are done (zero: never), and the seconds a model
    // stays loaded before it may be made to.
    std::uint32_t models_switch_seconds = 30;
    std::uint32_t models_hold_seconds   = 60;
    // The option layers after the artifact path (configuration files, then the command line),
    // router options removed: what router mode starts each model with.
    std::vector<product::ArgumentLayer> model_layers;

    [[nodiscard]] bool router() const noexcept { return models_dir || models_preset; }
    bool mlp_a8_decode      = false;
    bool prefill_a8         = true;
    bool fp8_fuse_rmsnorm   = false;
    bool fp8_fuse_gated_norm = false;
    bool ada_fp8             = false;
    AdaFp8Fallback ada_fp8_fallback = AdaFp8Fallback::A16;
    bool nvfp4_w4a8_int     = false;
    bool int4_w4a8          = false;
    bool nvfp4_w4a16        = false;
    bool prefill_cublas     = false;
    bool fast_prefill       = false;
    bool gguf_shared_scales = false;
    bool prefill_cublas_projections = true;
    // Explicit total CUDA Graph driver-state allowance in MiB; 0 keeps the computed allowance.
    std::uint64_t cuda_graph_allowance_mib = 0;
    bool allow_prefix_reuse = true;
    // Offer shared-prefix candidates on a content-independent token grid so unrelated callers whose
    // prompts merely start alike converge on the same frontier. Off by default: it adds host-side
    // candidate work to every request and only pays for itself on a multi-tenant preamble.
    bool auto_prefix_grid = false;
    // --derive-session-keys: a request that names no session (Chat Completions, Messages) gets
    // one derived from its instructions and first user message, so its conversation keeps a
    // session lineage and LiveSession retention like a Responses conversation.
    bool derive_session_keys = false;
    // --lenient-assistant-history: Responses input whose assistant content or reasoning follows
    // function_call Items joins that run's turn instead of failing with invalid_assistant_history.
    bool lenient_assistant_history = false;
    // --lenient-image-detail: an OpenAI image detail other than auto, low or high is read as auto
    // instead of failing with image_detail_not_supported.
    bool lenient_image_detail = false;
    // Directory for /slots session files; empty disables slot save/restore.
    std::filesystem::path slot_save_path;
    // Spill an involuntarily evicted session back to the slot file it was last saved to or
    // restored from. Requires slot_save_path.
    bool auto_save_evicted = false;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    // --graft NAME=PATH, repeatable: phantom-kv grafts a request may select with "graft": NAME.
    std::vector<GraftSource> grafts;
    // --default-graft NAME: graft applied to a request that states none ("graft": "" opts out).
    // Empty means no default; otherwise it names an entry of `grafts`.
    std::string default_graft;
    // --lora, --lora-scaled, --lora-init-without-apply, --control-vector, --control-vector-scaled
    // and --control-vector-layer-range: the adapters a request's `lora` names by index, and the
    // control vectors every request runs with.
    product::SteeringFlags steering;
    // --prefill-tail and --iq1m-experts.
    product::PromptRouteFlags prompt_routes;
    std::optional<std::uint32_t> default_thinking_budget;
    // --thinking-answer-reserve: the output tokens a thinking request keeps for its answer
    // (ThinkingControlOptions::answer_reserve).
    std::uint32_t thinking_answer_reserve = ninfer::ThinkingControlOptions::kDefaultAnswerReserve;
    // --reasoning-loop off|stop|conclude: the reasoning-loop guard for every thinking request,
    // constrained ones included (off by default).
    ninfer::ReasoningLoopAction reasoning_loop = ninfer::ReasoningLoopAction::Off;
    // Effort for requests that name none; a request that disables thinking is left alone.
    std::optional<RequestedReasoningEffort> default_reasoning_effort;
    // End-of-thinking message fed to the model when it hits the thinking budget; empty
    // preserves the model's built-in control suffix.
    std::string thinking_budget_message;
    // Output limit for a request that omits one. Unset means the Engine's concurrent lane budget:
    // see request_limits().
    std::optional<int> default_max_tokens;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    // --log-colours on|off: on colours the console log's levels and statistics, off keeps it plain;
    // unset colours the levels on a console only.
    std::optional<bool> log_colours;
    // --log-stats-panel on|off|graph: pin the session statistics beneath the console log
    // (terminal only). graph adds live prefill/decode bars and sparklines.
    bool log_stats_panel   = false;
    bool log_stats_graph   = false;
    bool enable_webui      = true;  // serve a WebUI compiled in with NINFER_WEBUI_DIR
    // --webui-mcp-proxy: relay the WebUI's MCP traffic at /cors-proxy. It reaches any http host it
    // is given, so it stays off unless asked for by name.
    bool webui_mcp_proxy = false;
    // --ui-config-file: the file's JSON object of WebUI settings, compact; /props reports it as
    // ui_settings, which llama.cpp's WebUI applies as its defaults. Empty without the option.
    std::string ui_settings;
    bool structured_output = false; // accept JSON/JSON Schema constrained requests
    // ninfer::EngineOptions::prompt_logprobs: score the prompt of /v1/completions echo + logprobs.
    bool prompt_logprobs = false;
    // --decision-max-cot-share (0..1, unset = uncapped) and --decision-cot-window (0 = all-time,
    // default 1000): sliding-window escalation cap shared across decision requests.
    std::optional<double> decision_max_cot_share;
    std::size_t decision_cot_window = 1000;
    // --banned-script (repeatable): the scripts whose letters the reply to a request that names
    // none (banned_scripts) never contains, normalized; needs structured_output. Empty bans none.
    std::vector<std::string> banned_scripts;
    bool concurrent_prefill = true; // admit to free lanes while other requests prefill
    // --recover-invariant-failures: a worker logic_error fails the active requests, not the Engine.
    bool recover_invariant_failures = false;
    // --unconstrained-response-format: without structured_output, generate a JSON or JSON Schema
    // request unconstrained instead of refusing it, for clients that always send a format.
    bool unconstrained_response_format = false;
    // --strict-tools: the tools whose arguments stay under their schema without asking for it, for
    // clients that never send `strict` or send false on every tool; needs structured_output.
    ninfer::StrictTools strict_tools = ninfer::StrictTools::Declared;
    // --no-structured-output-instruction: a request with a response format keeps its messages as
    // sent, without the leading format instruction; the token grammar alone enforces the format.
    bool structured_output_instruction = true;
    // --assistant-prefill: a Chat Completions request whose last message is the assistant's
    // continues that message in place, as /v1/messages always does.
    bool assistant_prefill = false;
    // --usage-chunk-choice: emit the streaming usage chunk with a zero-delta choice instead of the
    // OpenAI-conformant empty choices array. Strict client parsers (GitHub Copilot) reject the
    // empty array as "Response contained no choices"; the extra choice is inert for other clients.
    bool usage_chunk_choice = false;
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    // --post-thinking and --post-thinking-*: thinking requests switch to these overrides (omitted
    // fields from the model's post-thinking preset) from the token after reasoning closes. Without
    // them a request opts in with its own `post_thinking` object.
    std::optional<SamplingOverrides> post_thinking_overrides;
    bool greedy                 = false; // --greedy: force temperature 0 (exact argmax)
    bool gumbel_sampling        = false; // --gumbel-sampling (EngineOptions::gumbel_sampling)
    product::LogLevel log_level = product::LogLevel::Info;

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
    // The options the server was parsed from after its configuration files and command line were
    // merged (product/option_layers.h), secrets redacted: the server-start record and a router's
    // /models report them.
    std::vector<std::string> effective_arguments;
};

// Parse-time limits. A request that omits max_tokens / max_completion_tokens / max_output_tokens
// gets --default-max-tokens when set; otherwise GenerationService asks the Engine for the largest
// budget that still lets every configured lane be admitted at once (the remaining context with one
// lane).
[[nodiscard]] inline RequestLimits request_limits(const ServeOptions& options) noexcept {
    return RequestLimits{.default_max_tokens        = options.default_max_tokens,
                         .max_context               = static_cast<int>(options.max_context),
                         .assistant_prefill         = options.assistant_prefill,
                         .lenient_assistant_history = options.lenient_assistant_history,
                         .lenient_image_detail      = options.lenient_image_detail};
}

// argv, with its --config files (product::read_command_line).
ServeOptions parse_serve_options(int argc, char** argv);
// One run's artifact and option layers: a router's model.
ServeOptions parse_serve_options(const product::CommandLine& command_line);
// The options copy `index` of --copies runs with: the server's, parsed again with that copy's
// device list in place of --copies, so options that need several devices fall away where it has
// one. Copies after the first keep files of their own (--prefix-cache-file, --disk-kv-path).
ServeOptions copy_options(const ServeOptions& options, std::size_t index);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name);
std::string serve_usage_text(const char* argv0);

} // namespace ninfer::serve
