# Dense Qwen4

NInfer runs dense Qwen4 (`Qwen4ForCausalLM`, the text component of
`Qwen4ForConditionalGeneration`, text `model_type` `qwen4_text`): the blocks of
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html) (`Qwen4ExpForCausalLM`) with a SwiGLU MLP in every
layer and in the MTP block in place of the MoE, and no PLE. It is a form of the Flash-Next family:
the same load, executor, Engine core, frontend, context cache, MTP drafting and tensor parallelism.

No dense Qwen4 checkpoint is public (checked 2026-12-04: Qwen's only Qwen4 releases are
[Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) and its FP8 form). transformers implements the model since
its pull request 51678 (merged 2026-12-03; `Qwen4Config`, `Qwen4ForConditionalGeneration`):
Flash-Next's blocks with a SwiGLU MLP and without PLE, the Gated DeltaNet output gated by
`output_gate_type` or, where the config leaves it out, by `hidden_act` (SiLU). The converter takes
the config and tensor names transformers saves, and the FP64 reference matches its model
([checks](#checks-against-transformers)). transformers' config defaults (hidden 2048, 16 query and
2 KV heads, 32 Gated DeltaNet value heads, an MLP of 12,288, hyper-connection rank 320, 16 indexer
heads of 256) carry a mark that no checkpoint checked them, and the engine does not implement that
geometry. The geometry it accepts follows the public preparations for a dense Qwen4-27B:
TensorFold's `docs/recipes/qwen4-dense.md`, tqllm's pull request 15, and the shapes of the
"Qwen4-27B dense" kernels in Intel's vllm-xpu-kernels pull request 22 (hidden 5120,
hyper-connection rank 640, 24 query and 4 KV heads of 256, 48 Gated DeltaNet value heads of 128, an
MLP of 14,336). optimum-intel's pull request 2173 (open on 2026-12-03) exports Qwen4-27B checkpoints
of another form: their attention is plain gated full attention without the sparse-attention
indexer. The engine requires the indexer and refuses such a checkpoint. Qwen's Qwen4-Max is an API
model with the same organs as Flash-Next, and its announcement says smaller Qwen4 models will be
open-sourced in the same lineage. Until a release exists, the code is checked on a synthetic
checkpoint of the 27B geometry ([checks](#checks-on-a-synthetic-checkpoint)); a release whose config
or tensor names differ needs the converter and the config parser adjusted, and its weights need the
checks below.

## What the engine accepts

`tools/convert/qwen4_exp.py` reads `config.json` of an `architectures`
`["Qwen4ForConditionalGeneration"]` or `["Qwen4ForCausalLM"]` checkpoint and the C++ parser
(`src/models/qwen4_exp/config.cpp`) checks the text config it writes. Both refuse every other value
by name.

| Field | Accepted |
|---|---|
| `hidden_size`, `hc_lowrank` | 2560 and 320, or 5120 and 640 (`hc_count` 4) |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 24 query heads of 256 over 2 or 4 KV heads, `attn_output_gate` |
| `output_gate_type` | `"sigmoid"` or `"silu"`; absent or null is `hidden_act` (SiLU), as in transformers |
| `linear_*` | Gated DeltaNet with 16 key heads and 48 value heads of 128, a convolution of 4 |
| `indexer_*` | 4 indexer heads of 128, one key head, compression 4, budget 2048 (required) |
| `intermediate_size` | a multiple of 256 (the MTP block's `intermediate_size` defaults to it) |
| `layer_types`, `num_hidden_layers` | any number of `linear_attention` and `full_attention` (or `indexed_attention`, the name transformers saves) layers; without the list, every `full_attention_interval`-th layer is sparse attention |
| `ple_layer_ids`, the PLE and n-gram fields, `seed` | refused unless absent, null or empty: transformers' Qwen4 has no PLE |
| MoE fields, `mlp_layer_types` other than dense | refused |
| A loop adapter (`loop` component, `--loop-adapter`) | refused: its updates target a router and a shared expert ([Looped Qwen](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)) |

Without PLE the model has no n-gram table: the converter refuses `--components ngram` and the
engine the n-gram table options (`--ngram-table`, `--ngram-residency` and the others) for it.

## Converting

The checkpoint's safetensors are the source; no GGUF layout of dense Qwen4 exists, and the
converter refuses `--source gguf` and `--source pack` for it.

```bash
# Text and MTP block in one file.
python3.11 -m tools.convert --model models/Qwen4-27B --recipe qwen4_dense \
  --components text,mtp --out models/qwen4-27b-ninfer-v3.ninfer

# With the Vision tower (`model.visual.*`) of a Qwen4ForConditionalGeneration checkpoint; the
# folder also needs preprocessor_config.json and video_preprocessor_config.json.
python3.11 -m tools.convert --model models/Qwen4-27B --recipe qwen4_dense \
  --components text,mtp,vision --out models/qwen4-27b-vision-ninfer-v3.ninfer
```

A checkpoint whose root has no `tokenizer.json` but a `tokenizer-compat` folder with one (the form
of the [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) release) gives the tokenizer, its
config and its chat template from that folder. A template that writes the answer right after
`</think>`, as the 35B's does, is read at startup the same way
([chat template](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#chat-template)).

The `qwen4_dense` recipe sizes the 27B geometry for one 24 GB card:

| Parameters | Format |
|---|---|
| MLP gate and up | Q4 (`q4_g64_fp16`) |
| MLP down | Q5 (`q5_g64_fp16`) |
| Gated DeltaNet and attention query and key | Q4 |
| Their other projections (value, z, gate, output) | Q5 |
| Hyper-connection down, up and inject | HC8 (`gguf_q8_0`, the Flash-Next GGUF releases' kernels) |
| Token embedding, head | Q8, Q6 |
| MTP block's MLP and attention | Q8 |
| Indexer, norms, convolutions, Gated DeltaNet `a`/`b` projections, Vision tower | kept as stored (BF16) |

At the 27B geometry with 64 layers this artifact measured 19.4 GB (17.6 GiB of device weights)
and 20.3 GB with the Vision tower, with the synthetic checkpoint's PLE layer and its 10.7 MB table
of that time; the 64-layer checkpoint without PLE measured 19.27 GB (17.4 GiB of device weights,
1,185 objects, 3 minutes 39 seconds on 32 CPU threads). A recipe file that assigns nothing keeps
every weight in BF16, the representation the FP64 reference compares. `--layers A..B` writes a
qualification slice of source layers A to B-1 with the embedding, the final mixer and the head, as
for Flash-Next.

## Running

```bash
# One GPU.
./build/apps/ninfer-serve models/qwen4-27b-ninfer-v3.ninfer --max-context 32768

# MTP drafting from the model's MTP block.
./build/apps/ninfer-serve models/qwen4-27b-ninfer-v3.ninfer --max-context 32768 \
  --spec mtp --draft-tokens 3

# Two GPUs as pipeline stages, or dividing every layer (Linux).
./build/apps/ninfer-serve models/qwen4-27b-ninfer-v3.ninfer --devices 0,1 --max-context 65536
./build/apps/ninfer-serve models/qwen4-27b-ninfer-v3.ninfer --devices 0,1 --tensor-parallel \
  --max-context 65536
```

`ninfer` and `ninfer-perplexity` take the same options. Everything the Flash-Next guide describes
for its text path applies: one to 64 concurrent requests in prompt chunks, the context cache with
host and disk images, a checkpoint inside a long last message, the prefix cache file and session
slots ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)), every Flash-Next `--kv-dtype`,
structured output, [banned words](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words), log probabilities, thinking budgets and
MTP drafts for up to eight requests at once. A prompt call of more than eight tokens attends on
tensor cores where they measured faster than the SIMT kernel: with two KV heads as in
[Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#prompt-attention-on-tensor-cores), with four for a BF16 or FP16
cache, `bf16p` too on Ampere and Ada, and on Turing every format but `bf16` and `bf16p`
([measurements](#prompt-attention-on-tensor-cores)). Tensor parallelism divides the Gated DeltaNet
key heads, the sparse-attention KV heads with their cache and the MLP rows in shares sized to each
card (`--tensor-split`); the head and the MTP block stay on the first device. The
devices' MLP partial sums are exchanged as FP32 and added in a fixed order, so the result depends on
the split (Flash-Next's expert sums are exact fixed-point sums).

Dense Qwen4 has no routed experts. The engine refuses `--expert-residency host|disk`,
`--expert-cache-mib`, `--expert-host-mib`, `--expert-dma-share`, `--expert-route-bias`, the other
hybrid-expert options and routing profiles for it. No DFlash2 drafter exists for it. Its prompt
calls run a chunk at a time: the layer-major spans in which Flash-Next reads each routed expert once
for several chunks are off for it, and one MLP call over a span's chunks is not implemented or
measured.

`--vision` runs the artifact's `vision` component: the checkpoint's Qwen3.5 Vision tower, whose
merger writes the text model's hidden width, resident on the device or streamed from pinned host
memory (`--vision-residency overlay`) through the Flash-Next Vision path
([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)), with images and
video in the context cache.

## Checks on a synthetic checkpoint

[`qwen4_synthetic.py`](../tools/reference/qwen4_synthetic.py) writes a safetensors
checkpoint of the geometry in `tests/fixtures/qwen4` with seeded random weights: 64 layers of 5120
with 4 KV heads and an MLP of 14,336, and the MTP block.

```bash
python3.11 -m tools.reference.qwen4_synthetic --out models/qwen4-synth \
  --tokenizer models/Qwen3.8-Flash-Next
python3.11 -m tools.convert --model models/qwen4-synth --recipe qwen4_dense \
  --components text,mtp --out models/qwen4-synth.ninfer
```

Results on two RTX 3090s at 350 W (CUDA 13.4, sm_86, 2026-11-22). The dense model then still took
PLE: the 64-layer checkpoint had PLE on layer 1 with a table whose rows FP8 represents exactly
(55.7 GB of BF16), and an 8-layer model had none. These checks were not repeated on the 64-layer
model without PLE.

| Check | Result |
|---|---|
| Op tests at the 5120 geometry (hyper-connection, PLE injection, sparse attention with groups of 6 and 12) against their FP64 oracles; `compute-sanitizer` racecheck and synccheck | pass; 0 hazards, 0 errors |
| A 4-block slice in BF16 against the FP64 reference (`tools.reference.qwen4_exp --compare`, prefixes of 128 and 2,112 tokens, 16 steps each) | logits relative L2 2.8-3.0e-3, KL 0.7-1.3e-4; the top-1 token differs at 1 of 32 steps, where the FP64 logits of the two tokens differ by 0.025 |
| The same slice in the `qwen4_dense` recipe | relative L2 4.9-5.4e-2, KL 0.9-1.1e-2; top-1 differs at 5 of 32 steps (FP64 margins up to 0.22) |
| `ninfer_qwen4_exp_generate_real`: the 64-layer artifact on one GPU and as two stages; an 8-layer model without PLE | pass: graph and eager decode, steps in turn, batched repeats, restored sequence images, K/V-only steps, speculative repeats, packed prompts |
| `ninfer-perplexity`, 1,900 tokens, every Flash-Next `--kv-dtype` | mean NLL 16.5735-16.5755 (`bf16` 16.574581; `bf16p` and two stages equal to it; tensor parallelism 16.575851) |
| `ninfer_qwen4_exp_engine_real`, two stages, MTP with 1, 4, 8 and 15 drafts | pass except the checks that need a trained model (below) |
| Its media test on the 64-layer artifact with Qwen3.8-27B's Vision tower | pass: follow-up turns past an image, a new image after a reused prefix, a changed image encoded, images spilled to disk and restored by a restarted Engine |
| `ninfer-serve` with the context cache, a 1,612-token prompt three times | 1,595 and 1,607 prompt tokens reused (shared prefix, turn closure) |

`ninfer` with `--kv-dtype int8`, a 2,807-token prompt and 256 tokens, one request:

| Devices | Prompt | Decode |
|---|---:|---:|
| one RTX 3090 | 853 tok/s | 35.9 tok/s |
| two, `--tensor-parallel` | 1,150 tok/s | 45.4 tok/s |

On one RTX 5090 (32 GB, 600 W, its default limit; driver 595.99.02, CUDA 13.4.3, 2026-12-06) the
64-layer checkpoint without PLE decoded [Qwen4-35B-A3B's two-turn chat](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-5090)
at 77.6 and 77.4 tok/s without drafts, against 74.1 and 74.0 before the Flash-Next executor's
dependent launches, and at 57.3 and 57.2 against 55.2 and 55.2 with `--spec mtp --draft-tokens 2`
(0 of 508 drafts accepted), the same tokens in each pair. A dense model reads no weights ahead
([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): its MLP streams rows the whole layer
long, and with the lanes this checkpoint decoded at 69.4 tok/s on the card against 76.8 without.

Random weights do not check what a trained model does. The MTP block's drafts are not accepted (0
of 762), so `--spec mtp` decodes slower here (21.4 tok/s). The model emits no end-of-sequence token,
which the Engine test's EOS check needs. Near-tied tokens are common: plain and MTP decoding first
differ at a token whose top two log probabilities are 0.125 apart, and the Engine test's stop-token
case, which stops at the plain decode's sixth token, then runs to its output limit. The model's
quality, MTP acceptance and speed with real weights are unmeasured until a checkpoint is released.

## Checks against transformers

[`qwen4_transformers.py`](../tools/reference/qwen4_transformers.py) has transformers write tiny
random checkpoints of Qwen4 and of Qwen4 MoE with and without PLE (four layers of hidden 64, one of
them sparse attention whose indexer keeps 8 positions), runs each and the FP64 reference
(`tools/reference/qwen4_exp.py`) in FP64 on 40 tokens with an end-of-sequence token inside, and
converts their configs:

```bash
python3.11 -m tools.reference.qwen4_transformers --out /tmp/qwen4-transformers \
  --tokenizer models/Qwen3.8-Flash-Next --gate unset
```

Logits relative L2 on 2026-12-03 (transformers 5.26.0.dev0 at pull request 51678's merge, CPU); the
top-1 token is equal at all 40 positions in every case:

| `output_gate_type` | Qwen4 | Qwen4 MoE with PLE | Qwen4 MoE without PLE |
|---|---|---|---|
| `"sigmoid"` | 4.8e-7 | 1.6e-7 | 9.5e-7 |
| `"silu"` | 3.2e-7 | 1.0e-7 | 4.8e-7 |
| absent | 3.2e-7 | 1.0e-7 | 4.8e-7 |

Before this check the reference and the engine gated the Gated DeltaNet output with a sigmoid
whatever the config said; for a SiLU gate that gave a relative L2 of 1.07 (Qwen4) and 0.50 (Qwen4
MoE) on these checkpoints. The engine computes the SiLU gate with the `gated_rmsnorm` Op's SiLU
form, which Qwen3.5 runs; no GPU check ran on a Qwen4 model with that gate.

## Prompt attention on tensor cores

With four KV heads, each KV head has six query heads, and the tensor-core kernel puts them in its
16-row tile, so each staged K and V tile serves six rows instead of twelve. The sparse attention Op
at 1,024 queries over 2,051 positions (the first query at position 16,384), four KV heads, the SIMT
kernel's time over the tensor-core kernel's, 2026-11-23 (CUDA 13.4, the release build's
architectures):

| KV format | RTX 3090 | RTX 5080 | TITAN RTX |
|---|---:|---:|---:|
| `bf16` | 2.54 | 2.83 | 0.29 |
| `fp16` | 1.51 | 1.46 | 1.53 |
| `bf16p` | 1.09 | 0.98 | 0.22 |
| `int8` | 0.79 | 0.66 | 1.16 |
| `rk8v4` | 0.80 | 0.66 | 1.16 |
| `fp8` | 0.84 | 0.72 | 1.21 |
| `k8v4` | 0.84 | 0.72 | 1.24 |
| `nvfp4` | 0.86 | 0.71 | 1.21 |
| `rk4v4` | 0.84 | 0.67 | 1.21 |
| `rk4v4-e8` | 0.83 | 0.66 | 1.20 |
| `rk2v4-e8` | 0.80 | 0.68 | 1.13 |

The engine runs the tensor-core kernel where the column is above 1: `bf16`, `fp16` and `bf16p` on
Ampere and Ada (Ada follows the RTX 3090; no Ada card was measured), `bf16` and `fp16` on
Blackwell, every format but `bf16` and `bf16p` on Turing, whose BF16 tiles it emulates. Volta keeps
the SIMT kernel. `ninfer_sparse_attention_test` passes on the three cards with each kernel forced
for every call and with this choice, and `compute-sanitizer racecheck` on the RTX 3090 and the
TITAN RTX reports no hazards in the tensor-core kernel's calls of six query heads. The end-to-end
prefill speed of a model with four KV heads was not measured.
