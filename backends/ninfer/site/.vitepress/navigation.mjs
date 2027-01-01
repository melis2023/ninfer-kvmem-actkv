// Paths are relative to the VitePress base. Directory links open the corresponding README.
function group(text, entries, collapsed = true) {
  return {
    text,
    collapsed,
    items: entries.map(([text, path]) => ({ text, link: path.startsWith('/') ? path : '/docs/' + path }))
  }
}

export const sidebar = [
  group('Get started', [
    ['Overview', '/'],
    ['Documentation', '/docs/'],
    ['Supported GPUs', 'gpus'],
    ['Choose a model', 'choose'],
    ['Model downloads', 'models'],
    ['Launch recipes', 'recipes'],
    ['Troubleshooting', 'troubleshooting']
  ], false),
  group('Install and build', [
    ['Docker', 'docker'],
    ['Linux package', 'release-archive-linux'],
    ['Windows package', 'release-archive-windows'],
    ['Windows installer', '/scripts/standalone-windows/'],
    ['Build on Linux', 'build-linux'],
    ['Build on Windows', 'build-windows'],
    ['Launcher profiles', 'maintainer/launcher-profiles'],
    ['Device profiles', 'device-profiles']
  ]),
  group('Run a model', [
    ['Command line', 'cli'],
    ['Example inputs', '/examples/cli/'],
    ['CLI options', 'options'],
    ['Configuration files', 'configuration'],
    ['Memory and CPU', 'memory'],
    ['Expert storage', 'expert-disk-reads'],
    ['Speculative decoding', 'drafting'],
    ['N-gram proposals', 'ngram']
  ]),
  group('HTTP API', [
    ['Start the server', 'serving'],
    ['Endpoints', 'server-endpoints'],
    ['Chat Completions', 'chat-completions'],
    ['Responses', 'responses'],
    ['Anthropic Messages', 'messages'],
    ['Text and reranking', 'completion'],
    ['Images and video', 'media'],
    ['Structured output', 'structured-output'],
    ['Typed decisions', 'decisions'],
    ['Grafts and adapters', 'adapters']
  ]),
  group('Operate a server', [
    ['Startup flags', 'server-options'],
    ['Routing and replicas', 'routing'],
    ['Drafts and vision', 'server-drafting'],
    ['Request scheduling', 'scheduling'],
    ['Context cache', 'context-cache'],
    ['Logs and timing', 'request-logs'],
    ['Expert map', 'expert-map'],
    ['Monitor and watchdog', '/tools/monitor/']
  ]),
  group('Model families', [
    ['Qwen4-35B-A3B', 'qwen4-35b-a3b'],
    ['Dense Qwen4', 'qwen4-dense'],
    ['Qwen3.8-Flash-Next', 'qwen3-8-flash-next'],
    ['DeepSeek-V4.1-Flash', 'deepseek-v41'],
    ['Edge0', 'edge0'],
    ['Mistral 5 Nano', 'mistral5'],
    ['Flint', 'flint'],
    ['Gemma 4', 'gemma4'],
    ['Hy4-Flash', 'hy4-flash'],
    ['Inkling 2 Mini', 'inkling2'],
    ['Muse Glimmer 1.5', 'muse-glimmer'],
    ['Dexter-1', 'dexter'],
    ['Qwen loop adapters', 'looped-qwen'],
    ['Looped Flash-Next', 'looped-flash'],
    ['Looped Qwen4', 'looped-qwen4'],
    ['Looped DeepSeek', 'looped-deepseek']
  ]),
  group('Model internals', [
    ['Qwen4 execution', 'qwen4-execution'],
    ['Qwen4 drafting', 'qwen4-drafting'],
    ['Qwen4 qualification', 'qwen4-validation'],
    ['Flash-Next execution', 'flash-execution'],
    ['Flash-Next experts', 'flash-experts'],
    ['Flash-Next tables', 'flash-tables'],
    ['Flash-Next memory', 'flash-memory'],
    ['Flash-Next drafting', 'flash-drafting'],
    ['DeepSeek execution', 'deepseek-execution'],
    ['Gemma qualification', 'gemma-results']
  ]),
  group('Convert weights', [
    ['First conversion', 'weight-conversion'],
    ['Recipes by model', 'model-conversion'],
    ['Custom recipes', 'custom-conversion'],
    ['GGUF imports', 'gguf-conversion'],
    ['GGUF block formats', 'gguf'],
    ['Qwen4 checkpoints', 'qwen4-conversion'],
    ['Native Flash-Next', 'flash-next-native-dflash2'],
    ['Basalt packs', 'basalt-conversion']
  ]),
  group('Performance', [
    ['GPU comparison', 'gpu-comparison'],
    ['How to compare results', 'performance'],
    ['Ternary Bonsai', 'performance-bonsai'],
    ['Qwen3.6 and Qwen3.8', 'performance-qwen'],
    ['Qwen4', 'qwen4-performance'],
    ['Flash-Next and Edge0', 'performance-flash'],
    ['Flash-Next placements', 'flash-performance'],
    ['Gemma and Flint', 'performance-gemma-flint'],
    ['DeepSeek and Inkling', 'performance-deepseek-inkling'],
    ['DeepSeek tests', 'deepseek-results'],
    ['Inkling tests', 'inkling-results'],
    ['Perplexity', 'perplexity']
  ]),
  group('Measurement reports', [
    ['Methodology', 'performance/methodology'],
    ['Field reports', 'performance/field-reports'],
    ['Reference hardware', 'performance/reference-2026-09'],
    ['8 to 12 GB GPUs', 'performance/small-cards-2026-10'],
    ['Tesla V100', 'performance/tesla-v100-2026-10'],
    ['TITAN RTX', 'performance/titan-rtx-2026-10'],
    ['RTX 4090 FP8', 'performance/rtx-4090-fp8-a8-2026-11'],
    ['GGUF across GPUs', 'performance/gguf-cards-2026-11'],
    ['Bonsai 2.5 context', 'performance/bonsai-2-5-2026-11']
  ]),
  group('Engine architecture', [
    ['Maintainer guide', 'maintainer/'],
    ['Execution and ownership', 'maintainer/engine-architecture'],
    ['Qwen3.5 mathematics', 'maintainer/qwen3_5-model'],
    ['Flash-Next mathematics', 'maintainer/qwen4-exp-model'],
    ['Artifact format', 'maintainer/artifact-container'],
    ['Tensor encodings', 'maintainer/tensor-formats'],
    ['Storage layouts', 'maintainer/storage-layouts'],
    ['Pipeline stages', 'maintainer/pipeline-stages'],
    ['Tensor parallelism', 'maintainer/tensor-parallelism'],
    ['DFlash and DFlash2', 'maintainer/dflash'],
    ['DSpine', 'maintainer/dspine'],
    ['ReplaySSM', 'maintainer/replayssm-gdn'],
    ['Precision tradeoffs', 'maintainer/quality-trade-experiments']
  ]),
  group('Cache architecture', [
    ['Resource scheduling', 'maintainer/resource-scheduling-and-context-cache'],
    ['Paged KV store', 'maintainer/paged-kv-cache'],
    ['Sealed KV cache', 'maintainer/sealed-kv'],
    ['Hybrid prefix cache', 'maintainer/hybrid-prefix-cache-spec'],
    ['Admission and taps', 'maintainer/hybrid-admission'],
    ['Eviction', 'maintainer/hybrid-eviction'],
    ['Qualification', 'maintainer/hybrid-validation']
  ]),
  group('Benchmarks', [
    ['Run a benchmark', '/bench/'],
    ['Linear and recurrent', '/bench/op-benchmarks'],
    ['Attention', '/bench/attention'],
    ['Fused operations', '/bench/fused'],
    ['Speculation', '/bench/speculation'],
    ['Benchmark tools', '/tools/bench/'],
    ['Time to first token', '/tools/bench/ttft/'],
    ['TTFT fixtures', '/bench/fixtures/ttft/'],
    ['Compare servers', '/bench/ab/'],
    ['Agent workloads', '/bench/agentic_ab/'],
    ['Parameter sweeps', '/scripts/sweeps/']
  ]),
  group('Tests and evaluation', [
    ['Run tests', '/tests/'],
    ['Tests with weights', '/tests/models'],
    ['Capability evaluation', '/eval/'],
    ['Reference corpus', '/eval/corpora/perplexity-1m/'],
    ['Reference licenses', '/eval/corpora/perplexity-1m/THIRD_PARTY_NOTICES'],
    ['Held-out corpus', '/eval/corpora/perplexity-heldout-2026-09/'],
    ['Held-out licenses', '/eval/corpora/perplexity-heldout-2026-09/THIRD_PARTY_NOTICES'],
    ['Remote GPUs', '/scripts/pods/'],
    ['Multiple GPUs', '/scripts/multi-gpu-testing/'],
    ['GA100 probe', '/scripts/sm80-probe/']
  ]),
  group('Development', [
    ['Contributing', '/CONTRIBUTING'],
    ['Developer tools', '/tools/'],
    ['Build system', 'maintainer/build-system'],
    ['Op development', 'maintainer/op-development'],
    ['Direct I/O modules', '/kernel/ninfer-direct/'],
    ['Operational logging', 'maintainer/logging'],
    ['Release process', 'maintainer/release-process'],
    ['Contributors', '/CONTRIBUTORS'],
    ['Changelog', '/changelog']
  ])
]
