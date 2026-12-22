# AGENTS.md

These rules apply to the whole repository.

## Objective and scope

Complete the user's explicit deliverable within the applicable product and external contracts.
Choose a coherent solution with functional and numerical correctness, clear ownership, strong
architecture, and maximum performance at the requested scope. Do not sacrifice these goals to
reduce the diff or implementation effort. Evaluate complexity, maintenance cost, and verification
risk as engineering tradeoffs, not reasons to retain a known inferior design.

Before substantial work, identify the deliverable and its completion conditions. Work is relevant
when it completes that deliverable, preserves an applicable contract, resolves a material
uncertainty, or checks a realistic regression. A necessary redesign is in scope; unrelated cleanup,
hardening, compatibility, and benchmark campaigns are not. Address incidental findings when they
block the outcome or are inseparable from the selected implementation.

For analysis or design, deliver the explanation or design. For diagnosis, establish the cause and
supporting evidence; implement a fix when requested. For implementation, complete the selected
design across its affected implementations, callers, tests, tools, and active documentation.

The current product and architecture govern ordinary work. An explicit task may change them;
update the affected contracts and implementation together instead of treating the current design
as an immutable prohibition. Skills provide task-specific methods, not additional deliverables or
approval requirements beyond the user's instructions and the actual execution environment.

Apply the same scope when implementing a change, requesting a contribution and reviewing a PR.
Identify every model architecture, variant and GPU architecture that uses the affected mechanism.
Implement the change at its shared owner and cover equivalent paths in separate implementations.
Select behavior by capability, geometry and measured resources. Do not special-case the reporting
model, checkpoint or GPU. State any actual constraint and distinguish untested paths from exclusions.

Every change follows the [engineering rules](CONTRIBUTING.md#engineering-rules): lossless by
default, every model family, every platform, the best measured default, comparable measurements,
documentation of the current state, and the test and tooling conventions. When a task cannot meet a
rule, its report names the rule and the reason.

## Product and architecture

NInfer is a from-scratch C++/CUDA inference engine for maximum single-GPU performance, with an
optional layer pipeline across several GPUs on Linux and Windows. It implements
`Qwen3_5ForCausalLM` and `Qwen3_5MoeForCausalLM`; official Qwen3.6/3.8 artifacts and user recipes
use the same architecture, binding and execution path.
A dense artifact may carry a loop adapter (the `loop` component, `docs/looped-qwen.md`), or take one
from an overlay file at startup (`--loop-adapter`): its core layers run one to eight passes a token, each pass's visits with keys, values and states of their own,
with the adapter's low-rank updates and LoopCD-Hidden on the last pass. Native MoE routed experts may reside
on the GPU, in pinned host memory, or in the artifact's files, brought into whole-layer device
banks beside an optional persistent device cache (`--expert-residency host|disk`). Router and
shared experts remain resident; the GPU runs all model arithmetic, including the MTP MoE, except
the share of a decode call's host or disk expert misses that CPU threads compute
(`--expert-dma-share`), bit for bit as the GPU would.
Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`,
`src/models/qwen4_exp`) is a second, explicit family with its own load, executor and Engine core
(`runtime/engine/qwen4_exp_core`); it shares the Qwen3.5 frontend and Vision tower, runs up to
64 requests at once (one batched decode step between prompt chunks), takes a loop adapter as the
dense family does (its core layers' passes as visits of their own, `docs/looped-qwen.md`), and may keep its routed
experts off the GPU, in pinned host memory with a device cache of the most used
ones (`--expert-residency host`) or in the artifact's files, read into a device cache as each layer
routes to them (`--expert-residency disk`). Its n-gram table is stored in the model's artifact or
in a separate table artifact the model names by digest (`--ngram-table`), which any table of the
same hash constants and geometry may replace in any row format; it stays in that file,
read a row at a time, unless `--ngram-residency ram` loads it. A model with PLE requires its table
unless `--no-ngram-table` overrides that; a qualification layer slice without PLE needs no table.
Edge0-145B and Edge0-120B (`docs/edge0.md`) are a form of this family converted from Edge0's
release folders (`text_config.latent_moe`): each text layer's routed experts are latent experts in
8 groups (NVFP4, or Q3_K and IQ4_NL) between Q8_0 or Q4_0 group encoders and decoders, which
`moe_latent_gguf` runs with the family's placements, CPU share and tensor parallelism by whole
groups.
Dense Qwen4 (`Qwen4ForCausalLM`, `docs/qwen4-dense.md`) is another form of this family: the same
blocks with a SwiGLU MLP in every layer and in the MTP block in place of the MoE, hidden 2560 or
5120, 2 or 4 sparse-attention KV heads and no PLE, converted from its safetensors checkpoint. No
checkpoint is public; transformers implements it as Qwen4 (`Qwen4ForConditionalGeneration`), and
its geometry is inferred from third-party code. It has no routed experts (device weights only, no
CPU share), and several GPUs divide its GDN key heads, sparse-attention KV heads and MLP rows
(`--tensor-parallel`).
Qwen4-35B-A3B (`docs/qwen4-35b-a3b.md`) is the Flash-Next architecture at hidden 2048: 16 query
heads over 2 KV heads, 32 GDN value heads and 256 routed experts of width 512, eight a token, with
the family's placements, CPU share, MTP, Vision, loop adapter and tensor parallelism. Qwen released it on
2026-12-03 (`Qwen4MoeForConditionalGeneration`); its published artifacts are conversions of
Unsloth's GGUFs (`qwen3_8_flash_next_gguf`, the MTP block from the model's GGUF), and its
safetensors convert with `qwen3_8_flash_next` or, for disk residency and tensor parallelism,
`qwen3_8_flash_next_q8`; a ModelOpt NVFP4 checkpoint of it converts with
`qwen3_8_flash_next_nvfp4`, its routed experts kept as stored.
Native Qwen MoE, Gemma MoE, Flint, Hy4-Flash, Inkling 2 and Mistral 5 Nano also support host/disk expert placements, with
whole-layer device banks beside the optional persistent cache and the same CPU share of decode
misses.
Gemma 4 26B-A4B and the dense Gemma 4 31B (`Gemma4ForCausalLM`, the text component of
`Gemma4ForConditionalGeneration`; `src/models/gemma4`, `runtime/engine/gemma4_core`) are a third
explicit family converted from Google's QAT GGUFs (or a mixed-format GGUF of the same model) with
their ggml blocks kept as stored.
It shares the Qwen3.5 frontend (tokenizer, chat template, output channels and Gemma's tool-call
markup), runs one to 64 sequences in prompt chunks of 2048 tokens (narrower where memory is
short) with an F16 KV cache or any
`--kv-dtype` format, drafts with the release's multi-token-prediction assistant (the artifact's
`mtp` component, `--spec mtp`),
encodes images and video with the release's vision tower (the artifact's `vision` component, from
its llama.cpp mmproj; resident, streamed from pinned memory, or FP32 on CPU threads), and has no
pipeline stages; several GPUs divide the 26B's routed experts (`--tensor-parallel`), and the 31B,
which has none, runs on one GPU.
Flint (`FlintForCausalLM`; `src/models/flint`, `runtime/engine/flint_core`) is a fourth explicit
family converted from a llama.cpp GGUF of Recursive's release (Unsloth's UD-Q4_K_XL) with its ggml
blocks kept as stored. It shares the Qwen3.5 frontend in a Flint dialect (its pre-tokenizer, the
role-marker chat template, reasoning the model opens itself, GLM-4.7 tool calls), runs one to 64
sequences in prompt chunks of 2048 tokens with an F16 KV cache (or its full-attention blocks in
`int8`, `rk8v4` or `rk4v4` planes or sealed pages), drafts by context lookup only (`--lookup-ngram`; Recursive
publishes no draft model), and has no vision, rotation scaling or pipeline stages; several GPUs
divide its routed experts (`--tensor-parallel`).
DeepSeek-V4.1-Flash (`DeepseekV41ForCausalLM`; `src/models/deepseek_v41`,
`runtime/engine/deepseek_v41_core`) is a fifth explicit family converted from ISTA-DASLab's
GSQ-RCO GGUF (IQ1_M) and its Engram table GGUF with the ggml blocks kept as stored. It shares the
Qwen3.5 frontend in a DeepSeek dialect (the converter's transcription of the release's encoder as
its chat template, DSML tool calls, reasoning opened by the prompt), runs one to 64 sequences in
prompt chunks of 2048 tokens with FP8/FP4 caches, keeps the release's FP8/FP4 attention roundings,
drafts with the release's DSpark drafter (the `dspark` component, from beamster's STQ pack or
Unsloth's GGUF; `--spec dspark`) or by context lookup, and keeps its routed experts in pinned host
memory or in the artifact's files (read into bounded buffers, never mapped), CPU threads computing a
share of a decode call's misses from the stored IQ1/IQ2 blocks while the GPU copies the rest. Its
Engram table is embedded or a separate table artifact (`--ngram-table`), read a row at a time or
held in RAM. It encodes images with the release's vision tower (the artifact's `vision` component,
from the release's mmproj and its routing bias of image positions; resident or streamed from pinned
memory), and takes a loop adapter (its core blocks' passes as visits of their own, each with its
own window latents, `docs/looped-qwen.md`).
No video, rotation scaling or pipeline stages; several GPUs divide its host or disk experts
(`--tensor-parallel`, each device its own banks and copies).
Inkling 2 Mini (`Inkling2ForCausalLM`, the text component of
`Inkling2LoopForConditionalGeneration`; `src/models/inkling2`, `runtime/engine/inkling2_core`) is a
sixth explicit family and the engine's first looped transformer, converted from a llama.cpp GGUF of
Thinking Machines' release (Unsloth's UD-IQ4_XS) with its ggml blocks kept as stored: 24 stored
layers run as 48 visits, the core layers three times with the same weights, each visit with its own
keys, values and convolution histories. It shares the Qwen3.5 frontend in an Inkling dialect (the
release's message blocks, reasoning and JSON tool-call blocks that the model opens itself), runs
one to 64 sequences in prompt chunks of 2048 tokens with its full-attention visits' KV in MXFP8
(the default), `int8`, `rk8v4` or `rk4v4` planes, sealed pages or F16, the windowed rings F16, drafts with the
release's DSpark drafter (the `dspark` component; without `--spec` while one request runs) or by
context lookup, takes LoopCD-Hidden on its last pass as an option (`--loop-cd-omega`), encodes
images with the release's vision tower (the `vision` component; resident or streamed from pinned
memory), and has no rotation scaling, video or pipeline stages; several GPUs
divide its routed experts (`--tensor-parallel`).
Mistral 5 Nano (`Mistral5ForCausalLM`, NemoChonk Nano 95B-A7B Preview; `src/models/mistral5`,
`runtime/engine/mistral5_core`, `docs/mistral5.md`) is a seventh explicit family, converted from
Mistral's release (`mistral5_mxfp4`) with its MXFP4 routed experts kept as stored, the matrices the
release scales per 32 values as MXFP8 and other dense words in 12 bits: gated delta product mixers
and eight NoPE sparse-attention layers with an indexer on three residual streams, 512 sigmoid-routed
experts of width 768, ten a token. It shares the Qwen3.5 frontend in a Mistral dialect (Tekken v15,
the release's template, `[THINK]` reasoning, v15 tool calls), runs one to 64 sequences in prompt
chunks of 8192 tokens (spans of up to 65,536) with its
attention rows in E4M3 (`fp8`, the default), BF16, six lossy formats or sealed pages, drafts with its
MTP block (one to three drafts; without `--spec` two while one request runs, beside a context lookup
of 8) or by context lookup, encodes images with the release's Pixtral tower (resident or streamed from
pinned memory), and keeps its routed experts on the GPU, in pinned host memory or in the artifact's
files with the CPU share of decode misses. No video, rotation scaling or pipeline stages; several GPUs
divide its routed experts (`--tensor-parallel`, on the devices or from host or disk). Flash
422B-A24B's geometry runs through the same code (`docs/mistral5.md#flash-422b-a24b`).
Muse Glimmer 1.5 30B (`MuseGlimmerForConditionalGeneration`; `src/models/muse_glimmer`,
`runtime/engine/muse_glimmer_core`, `docs/muse-glimmer.md`) is an eighth explicit family, Meta's
dense model converted from Meta's NVFP4 checkpoint with its E2M1 codes, E4M3 scales and FP32
multipliers kept as stored, or with its text model from a llama.cpp GGUF (ISTA-DASLab's GSQ-RCO
IQ3_XXS) in the GGUF's own blocks: 52 blocks, three of each four over a 2048-token sliding window with
rotary positions and the fourth over the whole context without them, gated attention and capped
logits. It shares the Qwen3.5 frontend in a Muse dialect (messages that name their recipient,
reasoning in `self` messages, ATEM tool calls, reasoning efforts), runs one to 64 sequences in
prompt chunks of 2048 tokens with its full-attention blocks' KV in F16 or `int8`, `rk8v4` or
`rk4v4` planes or sealed pages, the sliding rings F16, drafts with the release's DFlash2 drafter
(the `dflash2` component) or by context lookup, encodes images and video with the release's vision
tower (the `vision` component, resident or streamed from pinned memory), applies OpenUncensored's
runtime ablation where the artifact carries it (the `ablation` component), and runs without rotation
scaling on one GPU or with attention heads, KV and MLP rows split over several GPUs.
Dexter-1 0.8B (`DexterPolicy`; `src/models/dexter`, `docs/dexter.md`) is Steelman Labs'
vision-language-action model: one forward pass a step answers with cursor rows, and nothing is
generated. It has an Engine route of its own (`ninfer::ActionEngine`, `include/ninfer/action.h`),
which `ninfer-serve` offers through the release's WebSocket protocol and a synchronous
`POST /v1/step`. Its towers' matrices are BF16 or INT8 with INT8 activations (an FP16 scale per 64
weights, an FP32 one per 64 activations). A step reuses the image embeddings, keys, values and
recurrent states of the part of its prefix that did not change, bit for bit. It runs on one GPU and
takes no KV formats, drafting, text endpoints, pipeline stages or tensor parallelism.
Flash-Next's dense and attention arithmetic runs on the GPU. Of a decode or verification call's
routed experts that the device cache lacks, CPU threads may compute a share from the host copy
while the GPU copies and runs the rest (hybrid execution, `--expert-dma-share`), including a share
the engine chooses from measured CPU and bus speeds; develop it where measurements show a gain.
The CPU's GGUF expert products reproduce the GPU's decode products bit for bit
(`gguf_expert_cpu`); a change to either side keeps them equal.
Develop the existing GGUF host-RAM and disk-streaming paths;
reuse published weights and the published IQ4 table when adding MTP. Disk residency uses the OS
page cache. An additional application-managed RAM cache of experts is not part of this delivery.
Keep the bounded transfer buffers and the device expert cache.
This line builds for **`sm_86`** (the RTX 30 series; that build also runs the RTX 40 series),
`sm_89`, `120a` (the RTX 50 series and RTX PRO 6000 Blackwell, CUDA 13.1 or newer except 13.2.0 and 13.2.1) and `sm_75`
(Turing: the TITAN RTX and RTX 20 series, Turing forms of the sm_80 instructions and Turing shapes
of the kernels past its 64 KiB of shared memory, `docs/maintainer/build-system.md`), with `sm_80`
(A100 class), `sm_70` (Tesla V100, CUDA 12.x only, its own small-T,
attention and prompt routes over emulated Ampere warp primitives) and `sm_60`/`sm_61` (Pascal: GTX 10 series, TITAN X/Xp, Quadro P-series, Tesla P40/P100; CUDA 12.x only, <=48 KiB FP32 SIMT small-T linear, causal attention and GGUF FlashAttention routes; `sm_61` measured on GTX 1080 Ti and 2x Tesla P40, `sm_60` compile-verified). The Docker pipeline packages
the native Debian 13 archives as `cuda12.9` (`60;61;70;75;80;86;89`) and `cuda13.4`
(`75;80;86;89;120a`), with all targets in each shared backend. Portable native packages also combine both CUDA backends
behind Toolkit-independent launchers, selecting one backend per process. It was tuned on the **NVIDIA
GeForce RTX 3090** (24 GB) first, and each card's kernel routes now come from its measured device
profile, built in for every card the Profile column of `docs/gpus.md` marks, from Pascal
to Blackwell. Upstream (`Neroued/ninfer`) targets `sm_120a` on RTX
5090 with native routes that this line's `120a` build does not compile by default; its schedules,
route tables and published measurements are not authoritative here -- every route table this fork
inherited and re-measured on sm_86 turned out to be wrong by 12-41%. Treat an upstream tuning
constant as a hypothesis until measured on the card in question. Windows builds and their
toolchain constraints are in `docs/build-windows.md`; this repository has no Windows test host and
the Native release workflow builds native multi-architecture executables but does not run GPU inference.

Generation uses one resident model on one GPU, or split into pipeline stages over up to eight
(`--devices`; each stage owns whole layers with their KV and state, and the head,
round state and sampling stay on the first device; design in
`docs/maintainer/pipeline-stages.md`). It runs startup-fixed concurrency of one to 64
requests (up to eight for block drafters), bounded FIFO ingress (whose one-token reads trade
places by remaining work), no active-request preemption, and one compact decode batch per round.
Tensor parallelism (`--tensor-parallel`) divides the GDN heads, the attention's KV heads with their
cache and the dense FFN rows or routed experts of a Qwen3.5-core model over the devices
in shares sized to each card (`--tensor-split`, or measured bandwidth and free memory), with the
head, the shared expert and MTP on the first; Qwen3.8-Flash-Next divides its GDN key heads,
sparse-attention KV heads and routed experts the same way, every device keeping the
hyper-connection stack; the other MoE families divide only their routed experts (expert
parallelism, an exact fixed-point sum of the devices' parts).
Generation and offline CausalScoring use the same public `.ninfer` Engine route. Delivered
capabilities and commands are documented in `README.md`, the product guides, and executable
`--help`. New mathematical architectures, execution platforms, large-scale/preemptive continuous
batching, and priority/QoS require an explicit product change. Another training instance or mixture
of existing representations does not require a checkpoint-specific execution registration.

This is a local, single-owner project with trusted local models, generated artifacts, and
local workflow. Do not derive requirements from a different deployment or trust model.

Keep these ownership boundaries visible when selecting a design:

- The C++ product reads v3 and v4 `.ninfer` artifacts and preserves v3 compatibility; CLI, serving, and inference benchmarks use the public
  Engine. NInfer has no Python model-inference route or installed/exported C++ SDK.
- Core owns physical primitives and raw transfers; artifact owns generic framing and
  materialization; Ops own closed mathematical and state-transition implementations.
- Models own fixed mathematics, config interpretation, logical parameter binding, frontend
  semantics and finite execution composition. Immutable Model data owns selected weights and
  resources; native Parameters supply the actual operands to planning and Program execution.
  Program owns mutable state, workspace, context stores and CUDA Graphs. Programs share no mutable
  state or device allocation.
- Converter recipes choose sources, formats, packing and per-input activation permissions. The
  loader validates, uploads and binds the stored representation. Native preparation, resource
  queries and execution enforce actual Op support; there is no whole-artifact capability registry.
- Runtime owns common execution contracts and Engine publication policy; product/serving own input
  acquisition and protocol translation. Model code does not acquire media or own transport.

Detailed model/runtime responsibilities and source ownership are defined in
[Engine architecture](docs/maintainer/engine-architecture.md). Read the relevant boundary before
changing it. Prefer explicit implementations for supported architectures. Do not introduce generic model
graphs, family base classes, plugin discovery, string-driven execution, hidden device allocation,
runtime weight repacking, or placeholders for hypothetical targets without a product requirement.

## Change consistency

Project-owned APIs, CLIs, Python tools, fixtures, reports, formats, and documentation do not preserve
backward compatibility. When replacing behavior, remove superseded aliases, fallbacks, transition
branches, and their tests within the affected contract. Leave unrelated paths alone.

Advertised OpenAI and Anthropic protocol behavior is an external contract. Changes update the
affected schema tests and serving documentation together.

Keep stable requirements in their existing active reference. Temporary plans are useful only for
active work; remove them when completed or abandoned. Maintain one current authority rather than
parallel `final`, `v2`, or `new-design` documents.

Follow the [documentation rules](CONTRIBUTING.md#documentation-describes-the-current-state).
Write all documentation, site labels and diagrams in English. Link readers to the published guides.
Update [the catalog](docs/models.md) for new models and [navigation](site/.vitepress/navigation.mjs) for new pages.
Keep full news in [CHANGELOG](./CHANGELOG) and ten dates in the README. Use **NInfer-all** on slides.
Before each commit, run `python3.11 docs/assets/render.py` from the repository root, and with a
change of sources `python3.11 scripts/check-include-boundaries.py` and
`python3.11 scripts/check-test-entries.py`.
Include the generated SVG changes with their inputs.
For site or navigation changes, run the [VitePress build](CONTRIBUTING.md#documentation-describes-the-current-state).

## Verification and completion

Select evidence to support the changed behavior and material claims. Tests should protect supported
observable behavior, mathematical or state semantics, and realistic regressions, including plausible
boundary failures that have not occurred yet. Avoid tests that merely mirror implementation,
freeze private file/class organization, or increase coverage numbers.

For numerical changes, identify represented public inputs, the independent mathematical oracle,
semantic cast/quantization/state boundaries, output criteria, and relevant real model shapes. Each
floating-point Op uses a naive FP32/FP64 oracle; exact transforms/codecs use an exact oracle. Packed
inputs are independently decoded with their stored scales. Qualify production routes directly
against that oracle, not another kernel or plausible model output. Private arithmetic need not
reproduce unfused materializations unless an intermediate is an observable semantic boundary.
[Op development](docs/maintainer/op-development.md) defines the full qualification contract.

Measure performance at the claimed scope. An Op microbenchmark establishes an Op result, not an
end-to-end improvement. Use whole-inference profiling when an in-scope end-to-end attribution is
unresolved; use kernel profiling when an identified kernel question can change the decision. Reuse
applicable evidence and stop collecting once the relevant alternatives can be distinguished.

Choose the affected checks, rather than running this table as a checklist:

| Change | Typical evidence |
|---|---|
| Documentation | affected links/references and `git diff --check` |
| C++ runtime/API | affected build targets and behavioral tests |
| Python tooling | Python 3.11 `py_compile` and affected tests |
| Artifact framing/binding/conversion | affected contract tests; real artifact when semantics require it |
| CUDA mathematics | independent oracle at relevant shapes and route boundaries |
| Memory or lifetime | affected execution; sanitizer for a concrete lifetime question |
| Performance | measurement at the claimed scope; profiling only for unresolved attribution |
| Serving | affected schema tests and observable request/stream behavior |

Record the target, relevant hardware/toolchain, workload or command, and summarized result needed
to interpret a material claim. Hashes, clean worktrees, full command transcripts, raw report
inventories, and exact probabilistic outputs are not default requirements. Use exact comparison for
exact outputs, and appropriate numerical or behavioral criteria otherwise. State checks that could
not run and their implications.

## Reporting and completion

Selective reporting and evidence gaming are prohibited, even when every disclosed
statement is individually true. For every implementation task:

1. Cover the entire agreed deliverable, its completion status, and all affected or
   evaluated dimensions: behavior, numerical semantics, interfaces, architecture,
   performance, resources, and maintenance. Distinguish completed, incomplete, and
   unverified work; never describe an unmeasured aspect as unchanged.

2. Put favorable and unfavorable findings in the final reply itself, including
   regressions, costs, rejected approaches, failures subsequently fixed, unresolved
   issues, and verification gaps. Explain their disposition. Group repetition
   without hiding distinct problems or exceptions. Small or unexplained adverse
   results must remain visible; attachments cannot substitute for disclosure.

3. Make comparisons representative and comparable. State the baseline, workload,
   conditions, metrics, coverage, outcome distribution, worst changes, and exceptions.
   Distinguish new capability, fallback replacement, and improvement to an optimized
   implementation. Keep claims within the measured scope; neither a best case nor
   an average may stand in for the full results.

4. Apply the same evidence standard to gains and regressions. Label uncertainty;
   do not dismiss slowdowns as noise without evidence. Explain changes to scope,
   baselines, methods, or acceptance criteria and preserve earlier adverse findings.
   Never change these choices to manufacture a favorable conclusion.

5. Reuse sufficient evidence. Additional or repeated checks must satisfy required
   verification, replace invalidated evidence, or resolve a concrete question that
   could change implementation or acceptance. Once the deliverable and acceptance
   conditions are satisfied, stop and report. Report review checks existing work
   and findings; it must not become a new audit, sweep, or reporting-tool project.
   Disclose remaining uncertainty without silently making it a new requirement.
   Disclosure does not excuse unmet completion conditions.

## Reference navigation

Read the authority relevant to the current decision; this is not a mandatory reading list.

| Decision | Entry point |
|---|---|
| Engineering rules for every change: lossless, families, platforms, defaults, measurements, docs, tests | `CONTRIBUTING.md` |
| Product capabilities and exact commands | `README.md`, executable `--help`; `docs/cli.md`, `docs/serving.md`, `docs/perplexity.md` |
| Execution, model/runtime ownership, scheduling, transactions, graphs | `docs/maintainer/engine-architecture.md` |
| Context resources, checkpoints, replicas; physical KV | `docs/maintainer/resource-scheduling-and-context-cache.md`; `docs/maintainer/paged-kv-cache.md` |
| Artifact, layout, codec, conversion, or model mathematics | model/artifact references and conversion guide linked from `docs/README.md` |
| Op contracts, implementation ownership, numerical/performance qualification | `docs/maintainer/op-development.md` |
| Test/benchmark commands and published performance | `tests/README.md`, `bench/README.md`, `docs/performance.md` |
| In-tree C++ interface | `include/ninfer/engine.h`; types in the headers `include/ninfer/types.h` lists |

[Documentation map](docs/README.md) routes to narrower authorities when needed.

## Local operations

Use `cmake --build <build-dir> -j` by default. Adjust parallelism when actual resource pressure
causes failures or interferes with the task, and briefly explain why.

Use a Python 3.11 interpreter explicitly; the default shell's `python3` may be a different
version, so check it before relying on it. Build trees, artifacts and profiles live where the host
keeps them (by convention `build/`, `models/`, `profiles/ncu/`, `profiles/nsys/`,
`profiles/bench/`); the toolchain is CUDA 12.8 or newer, and 13.1 or newer for `120a` (not 13.2.0 or
13.2.1).
Select model artifacts by explicit path, never glob order, modification time, or unqualified
“latest”. Source checkpoints and large artifacts are prerequisites; download or regenerate them
only when that work is in scope. Install or upgrade dependencies only when the task needs it.

Compilation needs no GPU. Executing CUDA tests, benchmarks or perplexity runs needs a free GPU; the
[pods harness](scripts/pods/README.md) runs them on rented hosts.

## Commits

Create commits only when requested. Commit subjects follow the
[tests and tooling rules](CONTRIBUTING.md#tests-and-tooling).
