# Benchmarks

`ninfer_bench` measures the complete public `ninfer::Engine` route against a `.ninfer` artifact.
The `bench/ops/` `ninfer_<op>_bench` executables measure central public Op contracts while leaving
implementation selection behind those contracts. Model benchmarks measure Program/model
composition. Correctness lives in the affected test suites; development rules are in
[`../docs/maintainer/op-development.md`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html).

The frozen request corpus for the separate black-box Serve TTFT tool is documented under
[`fixtures/ttft/`](https://iamwavecut.github.io/ninfer-all/bench/fixtures/ttft/). That client does not call the benchmark executables or
Engine directly.

Two black-box serve-level A/B rigs compare a control `ninfer-serve` build with this one over
the OpenAI API: [`agentic_ab/`](https://iamwavecut.github.io/ninfer-all/bench/agentic_ab/) replays interleaved agent sessions,
subagent fan-outs, compaction, retries and aborts in a closed loop and reports cache hits, TTFT,
cold prefill and output rates, with an optional arm on the hybrid prefix cache;
[`ab/`](https://iamwavecut.github.io/ninfer-all/bench/ab/) replays a fixed 14-request agentic workload.

| Reference | Use this page to |
|---|---|
| [Linear and recurrent benchmarks](https://iamwavecut.github.io/ninfer-all/bench/op-benchmarks.html) | Prepare fixtures and measure projections, embedding and GDN operations. |
| [Attention benchmarks](https://iamwavecut.github.io/ninfer-all/bench/attention.html) | Measure attention, input projection, KV appends and masks. |
| [Fused operations](https://iamwavecut.github.io/ninfer-all/bench/fused.html) | Measure SwiGLU, linear addition, pointwise and convolution operations. |
| [Speculation benchmarks](https://iamwavecut.github.io/ninfer-all/bench/speculation.html) | Measure verification, draft rounds and token decisions. |

## Build

`CMakeLists.txt` includes explicit registrations from `ops/`, `inference/`, `context_cost/`
and `models/qwen3_5/`. All executables remain under `build/bench/`; the Op registration helper
lives in `cmake/NinferBenchmarks.cmake`. Every microbenchmark is a program in the one
`ninfer_benches` executable (the same bundle mechanism as `ninfer_tests`, see
`cmake/NinferBundles.cmake`): run `build/bench/ninfer_benches <name> [args...]`, and
`ninfer_benches --list` prints the names. `ninfer_bench` stays its own executable.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNINFER_BUILD_BENCHMARKS=ON
cmake --build build -j --target ninfer_bench
```

The `dev` configure preset also enables all benchmarks, alongside products and tests; see
[Build system](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html) for presets and dependencies. Tests use a
Python interpreter; a benchmark-only configuration does not require one.

## DeepSeek V4.1 exchange

With benchmarks enabled, build `cmake --build build --target ninfer_v41_exchange_bench`.
Expose exactly two or four idle GPUs, with or without peer access. No model file is needed.

```bash
build/bench/ninfer_v41_exchange_bench 32
compute-sanitizer --tool racecheck --error-exitcode 73 build/bench/ninfer_v41_exchange_bench 1 0 1
```

The first argument is passes per sample. The optional last two arguments isolate graph
mode (0 eager, 1 graph) and transport (0 StageLink, 1 mapped) for correctness checks.
Without them, the benchmark reports median microseconds per step over seven alternating
samples after warmup. Each pass has 16 steps. Rows 1 through 8 and a mixed sequence use
synthetic Q8_1-shaped input, hidden size 5120 and six routes. Both paths run the same
synthetic peer work and fixed-point reduction and check every sum against an independent
integer reference. Timings include generation and verification, not model inference.

## Product benchmark

For a running server, use [compare_contexts.py](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#reproduce-the-comparison).
It uses the model tokenizer on fixed documentation and code excerpts at two prompt lengths.
The Engine benchmark below uses a corpus of token IDs.

The benchmark slices exact token counts from `bench/fixtures/bench_corpus.ids`, calls
`Engine::prepare_tokens()`, then calls `Engine::generate()` once for each repetition. It does not
have a private prefill/decode loop and does not call model implementation interfaces.

The matrix contains three independently measured test kinds:

- `pp{P}` prepares `P` tokens and requests one output token. This is the smallest request that runs
  the model; `prefill t/s` is `P / GenerationTimings.prefill_seconds`.
- `tg{G}` prepares a one-token seed outside the reported phase and requests `G+1` output tokens.
  The begin-round token belongs to prefill, leaving exactly `G` tokens in the reported decode
  phase.
- `pp{P}+tg{G}` uses the same `G+1` convention after a `P`-token prefill and reports both phase
  rates from the same generation call.

All benchmark requests use raw output, disable model-default stops, and disable prefix reuse. This
keeps the requested token count exact without adding another generation path. When the Engine
decodes in CUDA Graphs and the matrix contains decode work, one ordinary public generation request
primes the decode graph before warmups and measured repetitions.

## CLI

```text
ninfer_bench --weights <artifact.ninfer>
          [--corpus <ids-path>]
          [-p, --n-prompt <list>]
          [-n, --n-gen <list>]
          [-pg, --prompt-gen <P,G;P,G...>]
          [-r, --repetitions <n>] [--warmup <n>]
          [--max-ctx <tokens>] [--prefill-chunk <tokens>]
          [--kv-dtype <bf16|int8|fp8|nvfp4|k8v4>] [--fast-prefill-kernel]
          [--expert-residency <device|host|disk>] [--expert-cache-mib <N|auto>]
          [--embedding-residency <device|host>]
          [--expert-dma-share <F|auto>] [--expert-cpu-threads <n>]
          [--spec <mtp|dflash|dflash2> --draft-tokens <n>] [--lm-head-draft|--full-draft-head]
          [--device <id>] [--no-cuda-graph] [--profile-measured]
          [-o, --output <table|json|csv>] [--output-file <path>]
          [--config <file>]...
```

`--config` reads options from a [launch configuration file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files);
the artifact is its `weights` entry, and the command line overrides the file.

With no `-p`, `-n`, or `-pg`, the matrix is `pp512` and `tg128`.

Example:

```bash
./build/bench/ninfer_bench \
  --weights out/qwen3_6_27b.ninfer \
  -p 512,2048 -n 128 -pg '2048,128' -r 5 --warmup 1
```

Select a backend with `--spec mtp|dflash|dflash2 --draft-tokens K` (K=1..15 for every backend).
Drafts use the optimized proposal head when the artifact stores one; `--lm-head-draft` requires it
and `--full-draft-head` keeps the full output head. CUDA Graph decode is enabled by default. The
reports' `decode_path` (`cuda_graph` or `eager`, after the speculative backend) and `use_cuda_graph`
name the route the Engine ran, from `Engine::options()`: host or disk experts on Windows and WSL2
decode eagerly unless `--cuda-graph` asks for graphs.

`--expert-residency host|disk` keeps a MoE model's routed experts in pinned host memory or in the
artifact's files, as the CLI does; `--expert-cache-mib` sizes the device expert cache, and
`--expert-dma-share` and `--expert-cpu-threads` set the hybrid CPU share as `ninfer` does. The
report's configuration records the residency, the cache bytes and the delivery counters of the
whole run (`expert_routes`, `expert_hits`, `expert_admissions`, `expert_transferred_bytes`).

`--profile-measured` is a benchmark-only profiler boundary. It requires exactly one selected test
and `-r 1`, synchronizes after warmup, and brackets only the measured repetition with
`cudaProfilerStart/Stop`. Use it with an Nsight Systems `cudaProfilerApi` capture range so artifact
load, graph construction, and warmup do not enter topology counts.

For a DFlash2 companion artifact:

```bash
./build/bench/ninfer_bench --weights out/qwen3_8_27b_nvfp4.ninfer \
  -pg '2048,128' --spec dflash2 --draft-tokens 7 --lm-head-draft \
  --max-ctx 4096 --kv-dtype bf16 --warmup 1 -r 3
```

The benchmark disables context retention because every repetition is an independent root request.
Schema v16 records `speculative_backend`, `draft_tokens`, `ngram_draft_tokens`, `ngram_min_match`,
and the proposal head independently; JSON and CSV identify DFlash2 explicitly. MTP alone reserves
its extra lookahead KV margin. Schema v17 adds `rope_yarn_factor`.

`--rope-yarn-factor F` applies YaRN at a fixed factor in `[1,4]` to every position (default `1`,
native RoPE). It does not change the context the workload or `--max-ctx` selects, nor the artifact,
and long-context extrapolation is not a quality guarantee. Table, JSON and CSV reports record it.

The [ngram copy proposer](https://iamwavecut.github.io/ninfer-all/docs/ngram.html) runs alongside any selected neural backend, as the
product does: `--ngram-draft-tokens` defaults to 15 with `--spec` (1..63, `--ngram-min-match
4..64`), and `--ngram-draft-tokens 0` measures the neural drafter alone, as reports older than
this default did. Reports separate
ngram rounds, drafted tokens and accepted tokens from aggregate speculative counters; JSON includes
per-repetition values. A one-token `tg` seed is not a file-copy benchmark. Use a suitable
repeated-token corpus with `-pg`, verify the output separately, and require positive ngram
acceptance before attributing a speed change to copying.

### Inference speed-of-light estimate

`tools.bench.speed_of_light` adds a theoretical reference to a completed, non-speculative
`ninfer_bench` JSON run. It was inspired by [llm.q's speed-of-light accounting](https://github.com/IST-DASLab/llmq/blob/dev/src/utilities/sol.cpp),
which describes the idealized limit as the “fastest possible speed if the GPU was only running
strictly necessary matmuls at peak flop/s” in its [README](https://github.com/IST-DASLab/llmq#how-to-train-your-quantized-llm).
NInfer uses separate compute and weight-stream fractions because prompt and decode phases have
different likely limits. The analyzer reads only the v3 artifact directory and the public Engine
benchmark report; it does not load weights or run a second inference path.

```bash
./build/bench/ninfer_bench --weights out/qwen3_8_27b_nvfp4.ninfer \
  -pg '2048,128' --max-ctx 8192 --kv-dtype fp8 --warmup 1 -r 5 -o json \
  --output-file profiles/bench/sol_input.json
python3 -m tools.bench.speed_of_light \
  --report profiles/bench/sol_input.json \
  --artifact out/qwen3_8_27b_nvfp4.ninfer \
  --peak-tflops 1676 --hbm-gbps 1792
```

The peak values above are the nominal RTX 5090 FP4 compute ceiling and DRAM bandwidth.
The repository also records a measured 1674.5 GB/s pure-read ceiling for this card
(`tools/hbm_bandwidth_probe.cu`); claiming it instead of the nominal 1792 GB/s scales the
decode weight and KV fractions by 1792/1674.5 (about 7%) — the tighter floor for
read-dominated decode. Record which ceiling a result was claimed against.
`--json` emits all inputs, counts, times, and fractions for further analysis.
To see what a change bought against the roofs, keep the `--json` output of the
pre-change run and pass it to the post-change run with `--baseline`:

```bash
python3 -m tools.bench.speed_of_light --report before.json \
  --artifact out/qwen3_8_27b_nvfp4.ninfer \
  --peak-tflops 1676 --hbm-gbps 1792 --json > profiles/bench/sol_before.json
python3 -m tools.bench.speed_of_light --report after.json \
  --artifact out/qwen3_8_27b_nvfp4.ninfer \
  --peak-tflops 1676 --hbm-gbps 1792 --baseline profiles/bench/sol_before.json
```

The two runs must use the same model, ceilings, and per-test token counts. For each
matching test, phase, and roof it reports the measured time change and the fraction of
the pre-change gap to the roof that the change closed; a negative value moved the run
away from the roof. A baseline already at or above a roof reports `n/a` for that roof's
gap closure. Tests or phases present in only one run are listed as unmatched.
The tool requires schema v16, v17 or v18 and `--spec none`. It rejects speculative runs because proposals,
verification, and acceptance make output tokens an invalid proxy for executed model work.

Projection compute work is counted as `2 * matrix elements` for each executed text projection.
Prefill counts the output head once at the prompt frontier; decode counts it once per output token.
For MoE it counts the configured number of selected experts. The compute roof fraction is this
projection-only ideal time divided by the measured Engine phase time. It omits attention/GDN
arithmetic, quantization, launch, and data movement, so it is an optimistic partial floor, not a
GPU-utilization percentage. The optional decode weight fraction estimates encoded projection bytes
from artifact bindings — the token embedding table and non-text (vision) components are not
counted — and counts the smallest selectable MoE experts. The separate KV fraction
uses the reported KV payload per capacity token and the sum of decode attention positions. Each
divides estimated bytes by the supplied bandwidth and measured decode time. They assume one read
from GPU memory per needed weight or KV element; cache residency, repeated reads, and reuse can
change actual HBM traffic. Compare like workloads and inspect component timings before interpreting
a fraction as a bottleneck.

Reading a result. Measured on this card in September 2026: qwen3.8-27b (dense, NVFP4),
`pp2048+tg128`, 8k context, fp8 KV, nominal ceilings. Prefill measured 0.241 s against a
0.0595 s projection-FLOP floor — 24.7% of the compute roof; decode measured 1.765 s against
a 1.364 s weight-stream floor — 77.3% of the weight roof, or 82.7% against the measured
1674.5 GB/s read ceiling. Decode at concurrency 1 streams the full 17.80 GiB of selected
weights per token, so a weight fraction near its ceiling says the phase is bandwidth-bound;
the gap to the ceiling is non-projection work the roof does not count (attention, GDN,
dispatch, elementwise) plus projection kernels running below the claimed ceiling — component
timings separate the two. The low prefill fraction says prefill is not compute-bound at this
shape. These fractions are the concurrency-1, non-speculative baseline (the benchmark runs
one request per repetition), so do not transfer them to a served configuration — higher
concurrency, speculative decoding, or a different context length — without a matching
benchmark run.
## Context-cost calibration

`ninfer_context_cost_bench` measures the static coefficients used to compare context-cache
materialization alternatives. It is an offline tool, not a startup benchmark or runtime autotuner.
It has two independent suites:

- `transfer` measures one machine-level D2H/H2D/D2D roofline with the production paged-KV transfer
  primitives and representative PageMajor/HeadMajor geometries. Contiguous D2D batches independently
  vary bytes and operation count to represent StateImage components and identify device bandwidth.
  It uses synthetic non-compressible buffers and never inspects an artifact or loads a model.
- `prefill` loads one artifact through the public Engine and measures its Text/Vision recomputation
  cost under the canonical BF16/no-spec configuration. Its result is keyed only by hardware class
  and the actual Text/Vision `prefill_signature`.

The runtime models are:

```text
transfer = max(batch_ns + copy_operations * operation_ns,
               payload_bytes * ns_per_byte)
prefill  = chunks * chunk_ns
         + suffix_tokens * token_ns
         + attention_pairs * attention_pair_ns
         + vision_items * vision_item_ns
         + vision_patches * vision_patch_ns
```

`payload_bytes` is the actual copied payload, excluding Host arena padding. `copy_operations` is the
number of physical `cudaMemcpy*` calls implied by the page geometry and contiguous runs. Resource
kind, KV dtype, and speculative backend do not select different coefficients; any differences they
create are represented by those two physical quantities. For a suffix `S` after prefix `B`,
`attention_pairs = B*S + S*(S+1)/2`. `chunks` is the sum of
`ceil(segment_tokens/prefill_chunk)` across the actual prefill schedule's capture/rewrite segments;
with no such boundary it is simply `ceil(S/prefill_chunk)`.

Build the tool, then measure machine transfer without a model:

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_context_cost_bench \
  --suite transfer \
  --json profiles/bench/context_cost_transfer.json \
  --preset-out profiles/bench/context_cost_presets.json
```

Measure prefill separately when the GPU has room for the artifact:

```bash
./build/bench/ninfer_benches ninfer_context_cost_bench \
  --suite prefill \
  --artifact out/qwen3_6_27b.ninfer \
  --corpus bench/fixtures/bench_corpus.ids \
  --json profiles/bench/qwen3_6_27b_prefill_cost.json \
  --preset-out profiles/bench/context_cost_presets.json
```

`--suite all` performs transfer first, releases its fixtures, then loads the artifact for prefill.
The JSON report retains every repetition, median/MAD, floating and quantized coefficients, and
training/held-out predictions. A fit is accepted only when both training and held-out p95 relative
error are at most 35% for transfer and 15% for prefill, and materially different points in either
partition are never predicted in reverse order. Exact predicted ties are reported separately and
are allowed: they enter the runtime's deterministic semantic tie-break. Rejection writes the
report, exits with status 3, and leaves the preset unchanged.

`--preset-out` is valid for every suite. It atomically replaces only the component measured by that
suite: a transfer run updates the hardware node's three directions, while a prefill run updates one
prefill-signature entry and preserves machine transfer plus other entries. The resulting file is parsed by
the runtime's strict loader before publication.

[`context_cost_defaults.cpp`](../src/runtime/engine/context_cache/context_cost_defaults.cpp) is the sole table of
defaults compiled into the binary. JSON is not a build input: `--preset-out` produces a runtime
registry that can be selected immediately, without recompilation, through
`EngineOptions.context_cost.preset_path` or `ninfer-serve --context-cost-presets`. Resolution always
starts with generic numerical coefficients,
then independently applies matching compiled transfer/prefill values, then independently applies
matching external values. A malformed explicit file is an error; a missing hardware or prefill-signature
entry retains the preceding numerical layer. After real-scenario acceptance, a maintainer may
promote quantized values into the C++ table. The detailed `--json` report is diagnostic provenance
and is not a runtime input.

## Reports

Table, JSON, and CSV reports identify the architecture, model instance, artifact, Engine configuration,
load summary, memory capacity, KV payload, workspace peak, phase throughput, and speculative
statistics. JSON schema version 18 records the public value objects directly:

- `load`: architecture, public name, actual formats, prefill signature, load/upload time,
  file/H2D/staging bytes and Device/Host object counts;
- `memory`: weights/sequence/unified-workspace arenas, the optional non-additive Vision layout,
  planned context, KV storage, CUDA Graph allowance, and KV payload;
- each repetition's `timings`: prepare, Vision, prefill, decode, and total seconds;
- each repetition's `speculative`: window, rounds, drafted/accepted tokens, fallbacks,
  separate ngram rounds/drafted/accepted tokens, and per-position
acceptance.

Each test reports `workspace_peak_bytes` from the planned phase markers, including CUDA Graph
replay, and `workspace_allocator_peak_bytes` from host-side arena allocation activity. These are
intentionally separate: replay reuses captured addresses without advancing the host allocator.

`decode_output_tok_s` counts the requested `G` decode outputs. `decode_engine_tok_s` uses the
Program's speculative round statistics, so it also describes work performed by a final partially
committed speculative round. Reports also contain the command and machine information needed to
interpret a local measurement.

Raw reports and profiler captures remain local under `profiles/bench`, `profiles/ncu`, and
`profiles/nsys`.
