# Looped Qwen3.8 and loop adapters

Jason Titus's [Looped Qwen3.8-27B](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)
runs part of a frozen Qwen3.8-27B several times a token. A small adapter (62.85M FP32 parameters,
[sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B),
`v3.1/ckpt_200.safetensors`, MIT) reenters the core layers from what the last pass left and adds
low-rank updates to their projections; release v3.1.2 runs three passes with LoopCD-Hidden
([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) on the last. NInfer runs such an adapter as
the `loop` component of a Qwen3.5-core dense artifact: any model of the adapter's geometry takes it,
Qwen3.8-27B and its tunes and PrismML's Ternary Bonsai 2 and 2.5 among them. The transcription
follows the author's code ([jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) at
`7c8cecca`: `looped_qwen38.py` and its vLLM and mlx-serve plugins).

Jason Titus's adapters for Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash run the same way, as the
`loop` component of a Flash-Next or DeepSeek-V4.1 artifact
([Looped Qwen3.8-Flash-Next](#looped-qwen38-flash-next), [Looped DeepSeek-V4.1](#looped-deepseek-v41)).

Inkling 2 Mini, a looped model of its own family, takes LoopCD-Hidden and LoopCD-Logits as options
([Inkling 2](inkling2.md#loopcd-hidden)); an adapter takes LoopCD-Hidden only
([LoopCD-Logits](#loopcd-logits)).

## The mathematics

With `T` passes over the core layers 24-39 of the 64:

1. The prelude, layers 0-23, gives the anchor `a`. Pass 0 runs the core unchanged and leaves `m_0`.
2. Pass `p = 1 .. T-1` starts from `a + tanh(g_s) (rms_match(n(m_{p-1}), a) - a) + g_m B (A [n(m_{p-1}); n(a)])`
   (rank 128), and before each core layer adds `dk x + g B (A n(m_{p-1}))` (rank 128). Inside each
   core layer rank-16 LoRA updates (alpha 32) add to the Gated DeltaNet `qkv`, `a`, `b` and output
   projections, the attention `q`, `k`, `v` and output projections and the MLP's `up` and `down`,
   each gated by `1 + pass[p-1] + rem[T-1-p]`. Every gate and weight comes from the pass index and
   the passes remaining. The pass leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, RMS-matched to `m`, with `m_ref` the
   pass before the last (`prev`) or the first (`first`).
4. The coda, layers 40-63; with `T > 1` layers 40-51 add ungated rank-16 LoRA updates.

`T = 1` is the base model. Each pass is a sequence of visits with keys, values and Gated DeltaNet
states of their own: 64 + 16 (T - 1) visits, 96 at `T = 3`, so a token keeps 24 attention layers'
keys and values instead of 16 and a sequence 72 Gated DeltaNet states instead of 48. The visits
alias the stored layers' weights; the context cache, checkpoints, CUDA Graphs, pipeline stages and
tensor parallelism all work per visit. The adapter's matrices stay FP32; the low-rank products
accumulate in FP32 and add into the BF16 planes they update with one rounding. In a CUDA Graph each
product `A x` runs beside the base projection that reads the same input, and the update lands once
both are done.

## The published adapter

[WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3)
holds the v3.1 adapter as an overlay, `Looped-Qwen3.8-27B-v3.1.2-adapter-ninfer-v3.ninfer` (251,566,080
bytes, 0.23 GiB): every tensor FP32 as published, `passes: 3`, LoopCD omega 0.15 against the previous
pass. `--loop-adapter` attaches it to any of these artifacts:

| Base artifact | Weights | Its drafters, kept with the loop |
|---|---|---|
| [Official Qwen3.8-27B](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | the official groupwise-int recipe (Q4/Q5) | Qwen3.8-27B's MTP head, z-lab's DFlash2, proposal head |
| [Qwen3.8-27B GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | ISTA-DASLab's GGUF blocks | ISTA-DASLab's Q6_K MTP head, z-lab's DFlash2, proposal head |
| [Ternary Bonsai 2.5 27B PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) | PrismML's PTQ1_0 blocks | PrismML's MTP head, proposal head |
| [Ternary Bonsai 2.5 27B PQ2_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3) | PrismML's PQ2_0 as `t2_g128_fp16` | PrismML's MTP head, proposal head |
| [Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-v3) | PrismML's PQ2_0 as `t2_g128_fp16` | ProCreations' MTP head and DFlash2, proposal head |

The overlay carries no MTP head: each base keeps its own, which accepts more drafts at `T = 3` than the
release's calibrated head (`model-mtp.safetensors`, which reads the last layer's residual before the
final norm), with thinking on and off ([drafting](#drafting)).

## Converting

`--components loop` with the recipe `loop_adapter` writes the adapter as an overlay of its own; the
converter reads the adapter's metadata from `ckpt_200.json` beside it and stores every tensor as
published, in FP32. `--components loop,mtp --source mtp=model-mtp.safetensors --mtp-hidden pre_norm`
adds the release's calibrated MTP head (its projections Q8, `q8_g32_fp16`), which reads the residual
before the final norm. `--model` names the base checkpoint, whose config gives the widths; no base
weight is read or written, and an overlay has no tokenizer or other frontend resources.

```bash
hf download sliderforthewin/Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors v3.1/ckpt_200.json \
  model-mtp.safetensors --local-dir loop
# The published overlay: the adapter alone.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe loop_adapter --components loop \
  --source loop=loop/v3.1/ckpt_200.safetensors --device cpu \
  --name Looped-Qwen3.8-27B-v3.1.2-adapter-ninfer-v3 \
  --out models/Looped-Qwen3.8-27B-v3.1.2-adapter-ninfer-v3.ninfer
# The adapter with the calibrated MTP head, which replaces the base artifact's.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe loop_adapter --components loop,mtp \
  --source loop=loop/v3.1/ckpt_200.safetensors --source mtp=loop/model-mtp.safetensors \
  --mtp-hidden pre_norm --device cpu \
  --name looped-qwen3.8-27b-v3.1.2-mtp --out models/looped-qwen3.8-27b-v3.1.2-mtp.ninfer
```

`--components ...,loop` beside `text` bakes the adapter into a model's artifact instead, as the
`loop` component; the other options are the base model's
([weight conversion](weight-conversion.md)):

```bash
# The official recipe from the BF16 checkpoint, with its MTP head, Vision tower and z-lab's DFlash2 adapter.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe qwen3_8_27b \
  --source loop=loop/v3.1/ckpt_200.safetensors \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2,loop \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal --name Looped-Qwen3.8-27B-ninfer-v3 --out models/Looped-Qwen3.8-27B-ninfer-v3.ninfer
# Ternary Bonsai 2.5 with PrismML's MTP head from its -mtp GGUF.
python3 -m tools.convert --model /path/to/Qwen3.8-27B --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --source vision=/path/to/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf \
  --source loop=loop/v3.1/ckpt_200.safetensors --components text,vision,mtp,loop \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal --name Looped-Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3 \
  --out models/Looped-Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer
```

The GSQ-RCO IQ3_S model takes `--recipe qwen3_8_27b_gguf --source
gguf=Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --source vision=mmproj-Qwen3.8-27B-BF16.gguf` and keeps the
GGUF's MTP head; Bonsai 2 takes its PQ2_0 GGUF with ProCreations' MTP head and DFlash2 adapter as in
[weight conversion](weight-conversion.md#ternary-bonsai-2-and-25-27b).
On a Hadamard-rotated model (Bonsai) the adapter keeps its published matrices: its updates read
the unrotated inputs, which the engine normalizes or copies beside a rotated projection's input.

## Running

`--loop-adapter` attaches an overlay to the model's artifact: its `loop`, and its `mtp` when it has
one, replace the artifact's components of those names. The engine then runs the adapter's passes and
LoopCD unless options say otherwise:

| Option | Effect | Default |
|---|---|---|
| `--loop-adapter PATH\|OWNER/REPO[:FILE]` | the overlay, a file or a Hugging Face repository's | the artifact's own `loop`, if any |
| `--loop-passes N` | passes over the core, 1 to the adapter's 8; 1 runs the base model | the adapter's, 3 |
| `--loop-cd-omega X\|auto` | LoopCD-Hidden weight on the last pass; 0 turns it off | `auto`: the adapter's 0.15 with three or more passes, 0 below |
| `--loop-cd-ref prev\|first` | LoopCD's reference: the pass before the last or the first | the adapter's, `prev` |
| `--loop-cd-mode hidden` | LoopCD's form; an adapter refuses `logits` and `adaptive` ([LoopCD-Logits](#loopcd-logits)) | `hidden` |

```bash
ninfer neroued/Qwen3.8-27B-NInfer --loop-adapter WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3 \
  --prompt "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b."
```

`ninfer`, `ninfer-serve` and `ninfer-perplexity` take them. The overlay joins the artifact's
identity, and the other values enter the context cache's, so a cache made without the overlay or
with other values does not load. A request with thinking off runs without
LoopCD, as the author's evaluations do: every decode lane carries its own weight. The pass count is
fixed at startup because the keys, values and states are laid out per visit.

Everything else the base model does runs with the loop: prompt chunks, decode and verification of 1
to 64 requests, CUDA Graphs, every `--kv-dtype`, the context cache and its host and disk tiers,
perplexity and causal scoring, images, and every drafter. Refused with a loop adapter: `--lora`,
control vectors and grafts; `--tensor-attention positions`; a pipeline cut inside the core.

At `T = 3` the official artifact plans 17.4 GiB on a 24 GB card with an 8,192-token context against
17.0 GiB at `T = 1`; a token's keys and values take 1.5 times the bytes.

### LoopCD-Logits

An adapter refuses `--loop-cd-mode logits` and `adaptive`, which Inkling 2 runs
([LoopCD-Logits](inkling2.md#loopcd-logits)). LoopCD-Logits would run the coda, layers 40-63, a
second time from the reference pass's output, with keys, values and Gated DeltaNet states of its
own, and the head twice: at `T = 3` 120 visits a token instead of 96, the keys and values of 30
attention visits instead of 24 and 90 Gated DeltaNet states instead of 72 (+25% each). The nearest
measured cost is `T = 5`, 128 visits: Ternary Bonsai 2.5 PTQ1_0 with the overlay on an RTX 4090
(450 W, PCIe 4.0 x16), greedy, thinking off, 256 tokens after an 11,146-token prompt, reads the
prompt at 4.45k, 2.63k and 1.94k tokens a second at `T = 1`, 3 and 5 and decodes at 112.9, 67.2 and
48.8 tok/s (December 1, 2026). LoopCD-Logits at `T = 3` would cost about a quarter of the prompt and
decode rates (`T = 5` costs 26% and 27%), against 10% and 14% on Inkling 2, whose second coda is 6
visits beside 48. The release's evaluations and the author's code
([jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) at `0cdb44dd`, December 1, 2026)
use LoopCD-Hidden only, and its default weight of 0.15 against the previous pass is calibrated for
it; no evaluation of LoopCD-Logits with an adapter exists to choose a weight from.

### Several GPUs

Pipeline stages (`--devices`) cut the stored layers; every pass of the core runs on one device, so
a cut lies at layer 24 or before it, or at layer 40 or after it (`--stage-layers 30,34` is refused).
The automatic plan counts the core's passes and the adapter's bytes. Tensor parallelism
(`--tensor-parallel`) divides the adapter with the projections it updates: the expansions of the
`qkv`, query, key, value and MLP `up` updates take the rank's rows; the reductions of the output and
MLP `down` updates take the rank's columns, and their updates join the rank's FP32 partial before
the exchange. The Gated DeltaNet `a` and `b` updates, the entry, the mixers and LoopCD run whole on
every replica. A rank without key/value heads binds no attention updates.

## Drafting

Acceptance in tokens a round, greedy, thinking off, 384 tokens, the official artifact with the adapter:

| Drafter | Prose | Story | Code |
|---|---:|---:|---:|
| Qwen3.8-27B's MTP head, 3 drafts | 2.45 | 2.21 | 3.17 |
| the release's calibrated MTP head, 3 drafts | 2.40 | 1.89 | 3.02 |
| calibrated MTP head, 5 drafts | 2.62 | 1.96 | 3.39 |
| DFlash2 (z-lab), 5 drafts | 2.86 | 2.12 | 3.95 |
| DFlash2, 7 drafts | 2.86 | 2.27 | 4.56 |
| DFlash2, 15 drafts | 3.10 | 2.18 | 5.11 |
| DSpine (Tencent), 7 drafts | 2.58 | 2.06 | 5.46 |
| DSpine, 15 drafts | 2.58 | 1.91 | 5.55 |
| calibrated MTP head, 3 drafts, `--lookup-ngram 3` | 2.40 | 1.87 | 2.84 |
| `T = 1`: calibrated MTP 3, DFlash2 7, DSpine 7 | 2.77, 3.23, 2.62 | 1.94, 2.33, 2.02 | 2.92, 4.16, 4.61 |

The prompts: "Explain in three sentences why the sky is blue.", a 300-word story about a lighthouse
keeper, and an ISO 8601 parser in Python with an explanation. Context lookup added nothing beside
MTP. The drafters target the visits that leave the stored layers they were trained on: DFlash2's
taps read each layer's last visit, and DSpine's target is the model's 64 stored layers.

Each base model's own MTP head accepts more drafts at `T = 3` than the release's calibrated head,
with thinking off (the three prompts above) and on (1,024 greedy tokens: the first problem of AIME
2025 I, and a Python function merging intervals with a proof of it), so the published overlay carries
none and every base keeps its own:

| MTP head, 3 drafts at `T = 3` | Prose | Story | Code | Thinking, AIME | Thinking, code |
|---|---:|---:|---:|---:|---:|
| official, Qwen3.8-27B's head | 2.45 | 2.21 | 3.17 | 3.43 | 2.47 |
| official, calibrated head | 2.40 | 1.89 | 3.02 | 3.04 | 2.14 |
| GSQ-RCO IQ3_S, ISTA-DASLab's Q6_K head | 2.85 | 2.00 | 3.17 | 3.24 | 2.34 |
| GSQ-RCO IQ3_S, calibrated head | 2.69 | 1.81 | 3.09 | 3.04 | 2.03 |

On Bonsai the heads trained on Bonsai lead by more:

| Artifact, 3 MTP drafts at `T = 3` | Prose | Code |
|---|---:|---:|
| Bonsai 2.5 PTQ1_0, PrismML's head | 2.49 | 2.99 |
| Bonsai 2.5 PTQ1_0, calibrated head | 2.09 | 2.41 |
| Bonsai 2.5 PQ2_0, PrismML's head | 2.42 | 3.27 |
| Bonsai 2, ProCreations' head | 2.85 | 3.02 |
| Bonsai 2, calibrated head | 2.16 | 2.39 |
| Bonsai 2, ProCreations' DFlash2, 7 drafts | 3.36 | 4.20 |

How a head's later draft steps read the hidden state does not close the gap. Over the eight prompts
above (thinking off and on at `T = 3`, thinking off at `T = 2`) on the official base, 3 drafts, an RTX
PRO 6000 Blackwell, November 30, 2026, the mean tokens a round:

| MTP head and its draft steps' hidden state | Tokens a round |
|---|---:|
| Qwen3.8-27B's head, its own output (the engine's chain) | 2.72 |
| calibrated head, its own output | 2.53 |
| calibrated head, its own output re-weighted to the pre-norm residual | 2.47 |
| calibrated head, the target's last hidden for every step (the release's vLLM chain) | 2.16 |
| Qwen3.8-27B's head, the target's last hidden for every step | 2.41 |

Qwen3.8-27B's head with the engine's chain leads in each of the eight.

The draft count at `T = 3`, one request: decode in tok/s and tokens a round, the mean over four
prompts (the three above with thinking off, and the first problem of AIME 2025 I with thinking on,
1,024 tokens), one RTX 4090 (450 W), November 30, 2026; the best count of each drafter in bold:

| Base and drafter | 2 | 3 | 4 | 5 | 7 | 10 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official, DFlash2 | | 88.8 (2.91) | | 110.0 (3.65) | **120.5 (4.07)** | 111.8 (4.46) | 111.1 (4.62) |
| Official, MTP | 76.2 (2.41) | 84.9 (2.78) | 91.7 (3.12) | **91.9 (3.25)** | | | |
| Bonsai 2.5 PTQ1_0, MTP | 119.3 (2.31) | 133.9 (2.70) | **140.5 (2.96)** | 139.9 (3.09) | | | |
| Bonsai 2, DFlash2 | | | | 185.5 (3.51) | **196.8 (3.84)** | 192.6 (4.16) | |

The official base's DFlash2 takes seven drafts, as `configs/looped-qwen3.8-27b-dflash2.ini` sets.
One request with MTP gains 5 to 8% from four drafts over three. Four requests at once lose it:
Bonsai 2.5 PTQ1_0 as `configs/looped-bonsai2.5-27b-mtp.ini` serves it, four 384-token requests with
thinking off at a time, totals 305 tok/s with three drafts and 281 with four (four rounds each).

## Measurements

### The overlay and a baked adapter

The overlay on each base gives what the same adapter baked into that base's artifact gives, byte for
byte: the WikiText NLL below (the first 2,048 tokens of the first 16,000 bytes of `00.txt`, BF16 KV,
`T = 3` with LoopCD), a greedy answer and the MTP drafts of another (3 drafts), RTX PRO 6000
Blackwell, November 30, 2026:

| Base | Mean NLL, overlay and baked | Greedy answer | MTP, drafted tokens and decode speed |
|---|---:|---|---|
| Official Qwen3.8-27B | 1.615317 | identical, two prompts | not run |
| Qwen3.8-27B GSQ-RCO IQ3_S | 1.618665 | identical | identical: 345, 169.7 and 169.6 tok/s |
| Ternary Bonsai 2.5 PTQ1_0 | 2.060990 | identical | identical: 390, 202.3 tok/s |
| Ternary Bonsai 2.5 PQ2_0 | 2.060262 | identical | identical: 404, 203.2 tok/s |
| Ternary Bonsai 2 | 1.876473 | identical | identical: 363, 218.7 tok/s |

The speed table, the comparison with the release's vLLM plugin and the AIME runs under the release's
protocol ran with the overlay; the other measurements ran with the adapter baked into the base
artifacts, which gives the same values.

### Speed

| Official artifact with the overlay, code prompt, 384 tokens | Decode, tok/s | Tokens a round |
|---|---:|---:|
| `T = 1` | 88.5 | |
| `T = 3` | 56.7 | |
| `T = 3`, Qwen3.8-27B's MTP head, 3 drafts | 160.6 | 3.27 |
| `T = 3`, DFlash2, 7 drafts | 250.1 | 5.47 |
| `T = 1`, DFlash2, 7 drafts | 356.1 | 4.97 |

RTX PRO 6000 Blackwell Workstation Edition (600 W), greedy, thinking off, release 2026-11-30.3's
Linux CUDA 13.4 archive, November 30, 2026; `T = 3` two runs, within 0.1 tok/s, the others one run.
The `T = 1` DFlash2 row ran on release 2026-11-30.2, whose `T = 1` decodes at the same 88.5 tok/s;
against that release `T = 3` gained 2.7% (55.2), MTP 4.1% (154.3) and DFlash2 3.7% (241.1), with
the same tokens. `T = 3` decodes at 0.64 times `T = 1`; the visit count alone bounds it at 0.67 (64 of
96 visits), and the entry, mixers and low-rank updates take the rest. On release 2026-11-30.2, the
low-rank products in line instead of beside their projections gave 52.5 tok/s at `T = 3` against
55.0, 148.8 with MTP and 231.2 with DFlash2.

Every base with the overlay on one RTX 4090 (450 W), the same prompt, decode in tok/s with the
tokens a verify round in brackets, one run each, November 30, 2026:

| Base | `T = 1` | `T = 3` | MTP 3, `T = 1` | MTP 3, `T = 3` | DFlash2 7, `T = 1` | DFlash2 7, `T = 3` |
|---|---:|---:|---:|---:|---:|---:|
| Official | 54.2 | 35.0 | 146.7 (3.19) | 100.2 (3.27) | 222.8 (4.97) | 167.2 (5.63) |
| Qwen3.8-27B GSQ-RCO IQ3_S | 70.3 | 44.5 | 172.1 (3.11) | 121.4 (3.30) | 235.5 (5.04) | 171.4 (5.47) |
| Ternary Bonsai 2.5 PTQ1_0 | 123.6 | 73.1 | 241.4 (3.06) | 152.1 (3.06) | | |
| Ternary Bonsai 2.5 PQ2_0 | 105.6 | 64.3 | 266.2 (3.06) | 162.7 (2.92) | | |
| Ternary Bonsai 2 | 105.6 | 64.3 | 231.0 (2.80) | 169.6 (3.18) | 373.0 (4.56) | 252.7 (4.91) |

Bonsai 2.5 has no DFlash2 adapter. The MTP heads are each base's own; Bonsai 2's DFlash2 adapter is
ProCreations'.

Prompts through `ninfer-serve` after a warm-up request, thinking off, one RTX 4090 (450 W), a CUDA
13.4 build, November 30, 2026, prompt tokens a second, two runs each at `T = 3` within 1%:

| Artifact with the overlay | 2,278 tokens, `T = 1` | `T = 3` | 8,292 tokens, `T = 1` | `T = 3` |
|---|---:|---:|---:|---:|
| Official | 2,706 | 1,672 | 2,793 | 1,738 |
| Ternary Bonsai 2.5 PTQ1_0 | 4,709 | 2,840 | 4,590 | 2,808 |

`T = 3` reads prompts at 0.60 to 0.62 times `T = 1`, against the visits' bound of 0.67. A prompt
chunk's low-rank products take 16 x 32 tiles whose warps split the inputs, and its expansions give
each thread a row over eight columns; decode and verification keep the narrow kernels and their
values. The first prompt of a process at `T = 3` also creates cuBLAS, which projects the updated
Gated DeltaNet controls of 64 or more columns: 0.19 s on this host, inside the CLI's single prompt.

### Against the release's vLLM plugin

The release's vLLM plugin (`7c8cecca`) over the BF16 checkpoint (`Qwen/Qwen3.8-27B` revision
`37561816`) against NInfer with the official Q4/Q5 artifact and the adapter, BF16 KV, one window each:
the first 2,048 tokens of the first 16,000 bytes of WikiText `00.txt`, and 512 tokens of the plugin's
own greedy reasoning at `T = 1` on the first problem of AIME 2025 I. Mean NLL, RTX PRO 6000 Blackwell,
November 30, 2026:

| Run | WikiText, vLLM BF16 | NInfer Q4/Q5 | Difference | Reasoning, vLLM BF16 | NInfer Q4/Q5 | Difference |
|---|---:|---:|---:|---:|---:|---:|
| `T = 1` | 1.598530 | 1.623464 | +0.024934 | 0.404505 | 0.430001 | +0.025496 |
| `T = 2` | 1.596078 | 1.615331 | +0.019253 | 0.395738 | 0.420745 | +0.025007 |
| `T = 3` | 1.594852 | 1.615698 | +0.020846 | 0.393325 | 0.418917 | +0.025592 |
| `T = 3`, LoopCD 0.15, `prev` | 1.594581 | 1.615317 | +0.020736 | 0.394101 | 0.419052 | +0.024951 |

More passes lower the NLL in both: from `T = 1` to `T = 3` with LoopCD the WikiText NLL falls
0.003949 in vLLM and 0.008147 in NInfer, the reasoning NLL 0.010404 and 0.010949. What separates the two
is the base model's Q4/Q5 weights: 0.019-0.026 nats a token at every pass count, 0.025 at `T = 1`
without the loop; the loop adds no distance of its own. A Q8 reference could not run: the Gated DeltaNet and attention input projections have no Q8
route (their paired form takes Q4 with Q5).

### Against an FP64 reference

[`tools/reference/qwen3_5_loop.py`](../tools/reference/qwen3_5_loop.py) transcribes the base model
and the adapter in FP64 over a GGUF's decoded blocks. Over the first 446 targets of WikiText `00.txt`
with ISTA-DASLab's IQ3_S GGUF and the GSQ-RCO artifact (BF16 KV, one window):

| Run | FP64 reference, mean NLL | NInfer | Difference |
|---|---:|---:|---:|
| `T = 1` | 1.913866 | 1.915109 | +0.065% |
| `T = 2` | 1.926489 | 1.925869 | -0.032% |
| `T = 3` | 1.929020 | 1.929570 | +0.029% |
| `T = 3`, LoopCD 0.15, `prev` | 1.929884 | 1.928823 | -0.055% |
| `T = 3`, LoopCD 0.15, `first` | 1.930991 | 1.929799 | -0.062% |
| `T = 4`, LoopCD 0.15, `prev` | 1.929154 | 1.929656 | +0.026% |

The loop keeps NInfer within the base model's distance from the reference. On this text more passes
raise the NLL in both, and LoopCD moves it by less than that distance: the reference rises
0.04-0.10% with it, NInfer falls 0.04% or rises 0.01%.

### AIME 2025

All 30 problems, one sample each, thinking on with Qwen3.8's sampling (temperature 1.0, top-p 0.95,
top-k 20), at most 24,576 output tokens, scored by EvalScope 1.10.0's rule judge through the
repository's [evaluation coordinator](../eval/README.md), November 30, 2026:

| Artifact and arm | Score | Output tokens, mean (median) | At the cap | Wall time |
|---|---:|---:|---:|---:|
| Official with the adapter, `T = 3` with LoopCD (the default) | 24/30 (80.0%) | 8,719 (5,650) | 3 | 759 s |
| Official with the adapter, `T = 1` (the base model) | 19/30 (63.3%) | 13,496 (10,162) | 11 | 578 s |
| Bonsai 2.5 PTQ1_0 with the adapter, `T = 3` with LoopCD | 20/30 (66.7%) | 13,282 (9,371) | 9 | 1,512 s |
| Bonsai 2.5 PTQ1_0 with the adapter, `T = 1` | 20/30 (66.7%) | 14,151 (14,485) | 10 | 943 s |

The official artifact ran on an RTX PRO 6000 Blackwell Workstation Edition (600 W) with eight
requests at once and DFlash2's seven drafts, Bonsai on an RTX 4090 (450 W) with four requests and
three MTP drafts. On the official weights the loop solves five more problems with 35% fewer output
tokens; the adapter's release reports 73.3% for the base model and 90.0% for `T = 3` with LoopCD at
the same cap, one run of its own harness. On Bonsai
2.5 it solves the same 20 with 6% fewer tokens. With one sample a problem, each problem is 3.3
points.

### AIME 2025 under the release's protocol

The release's own AIME 2025 protocol (`scripts/vllm_eval_grid.py` and
`scripts/eval_public_coding.py` at `7c8cecca`: its prompt, reasoning effort `xhigh`, temperature
1.0, top-p 0.95, top-k 20, at most 24,576 output tokens, seed base + i for problem i, its grader),
November 30, 2026: the release's vLLM plugin (vLLM 0.34.0) over the BF16 checkpoint, a run's
problems all at once, on an RTX PRO 6000 Blackwell Server Edition (600 W), and NInfer with the
official Q4/Q5 artifact and the overlay through `ninfer-serve`, eight requests at once with DFlash2's
seven drafts, on a Workstation Edition (600 W); the seed-42 runs of both shared one Workstation
Edition. Each arm ran the
30 problems at the seed bases 42 (the release's), 1042, 2042 and 3042; vLLM's `T = 1` ran at 42 only.
Both engines give each prompt the same token count (115 to 916).

The release's grader also scores an answer cut off at the cap when the last number of its reasoning
is right; "finished and correct" counts only answers that stopped before the cap. "With 49K reruns"
reruns each capped answer with at most 49,152 tokens and counts it when the rerun finishes correct.

| Engine, weights and arm | Runs | Release's grader, mean (range) | Finished and correct | With 49K reruns | At the cap, mean | Output tokens, mean |
|---|---:|---:|---:|---:|---:|---:|
| vLLM plugin, BF16, `T = 3` with LoopCD | 4 | 23.75 (21-25) | 23.25 (21-24) | 26.75 (25-28) | 6.0 | 9,967 |
| NInfer, Q4/Q5 with the overlay, `T = 3` with LoopCD | 4 | 24.75 (22-27) | 24.50 (22-27) | 25.25 (23-27) | 4.0 | 9,001 |
| vLLM plugin, BF16, `T = 1` | 1 | 22 | 18 | 25 | 11 | 14,138 |
| NInfer, Q4/Q5, `T = 1` | 4 | 21.75 (21-24) | 19.50 (16-21) | 26.25 (25-27) | 10.25 | 13,896 |

- **Spread**: runs of one engine differ by up to five problems (NInfer at `T = 3`: 22 to 27). At
  the cap the two engines' `T = 3` means are about one problem apart, NInfer ahead; with the 49K
  reruns vLLM leads by 1.5. Four runs cannot separate either difference from the spread.
- **The loop**: in NInfer, `T = 3` solves 3.0 problems more than `T = 1` by the release's grader and
  5.0 more finished and correct, with 35% fewer output tokens.
- **With 49K tokens**: the reruns finish correct 14 of vLLM's 24 capped `T = 3` answers, 3 of
  NInfer's 16, 7 of vLLM's 11 capped `T = 1` answers and 27 of NInfer's 41; with them vLLM's `T = 3`
  solves 26.75, NInfer's 25.25, vLLM's `T = 1` 25 and NInfer's `T = 1` 26.25. Twelve capped `T = 3` answers of each engine fall on
  problems 13, 14 and 29 (from 0): vLLM finished problem 29 correct twice (42,064 and 47,347 tokens),
  NInfer none of these. The other capped answers reran correct in all 12 of vLLM's and 3 of
  NInfer's 4. The loop gains at the release's 24,576-token cap by finishing within it.
- **Unsolved**: problems 13 and 14 finish correct in no run or rerun, problem 29 only in those two
  vLLM reruns.
- **The release's rows** (its `aime_2025_official_*.jsonl`): `T = 3` with LoopCD 27 by its grader,
  24 finished and correct (three of its five capped answers end in the right number); `T = 3`
  without LoopCD 26 and 25; `T = 1` 22 and 19. Its 27 lies within NInfer's runs and above vLLM's;
  its 24 finished and correct is close to both engines' means.
- **The release's script as it is**: `scripts/vllm_eval_grid.py` itself at `T = 3`, seed base 42,
  gave 24 by its grader, 24 finished and correct, 5 at the cap. The data files it reads are not in
  the repository; its `aime_2025.jsonl` held the same 30 problems.
- **A thinking budget**: NInfer at `T = 3`, seed base 42, with `--default-thinking-budget 22528`:
  no answer at the cap (4 without), 25 finished and correct (23 without). The four answers that
  reached the budget closed their reasoning and answered, one correctly; the other differences fall
  on problems that finished in both runs, since eight requests at once do not repeat their tokens
  ([determinism](performance.md#determinism)).
- **Wall time**: the three new seed bases (90 answers) took 1,991 s in NInfer at `T = 3`, 1,802 s at
  `T = 1`, and 3,770 s in vLLM at `T = 3`.

### Several GPUs

Two RTX 4090s (450 W) without peer access, the official, GSQ-RCO IQ3_S and Bonsai 2.5 PTQ1_0
artifacts with the overlay at `T = 3`, a CUDA 13.4 build, November 30, 2026. Two pipeline stages cut
at layer 24 or 40 give one device's answers byte for byte, with thinking off and on and with three
MTP drafts, and one device's mean NLL (1.615897 for the official artifact over the 2,047 WikiText
tokens above, with the automatic stage plan). Tensor parallelism sums in another order, so its
answers differ from one device's, and its mean NLL moves about as far as the base model's does:

| Base | Mean NLL, one device, `T = 3` | Tensor parallel | One device, `T = 1` | Tensor parallel |
|---|---:|---:|---:|---:|
| Official | 1.615897 | 1.616872 (+0.060%) | 1.621334 | 1.622417 (+0.067%) |
| Qwen3.8-27B GSQ-RCO IQ3_S | 1.617447 | 1.618737 (+0.080%) | 1.614959 | 1.615708 (+0.046%) |
| Ternary Bonsai 2.5 PTQ1_0 | 2.062841 | 2.058161 (-0.227%) | 2.110901 | 2.109581 (-0.063%) |

Decode in tok/s with the code prompt at `T = 3`, one run each:

| Base | One device | Two stages | Tensor parallel | One device, MTP 3 | Tensor parallel, MTP 3 |
|---|---:|---:|---:|---:|---:|
| Official | 35.0 | 35.0 | 49.4 | 100.2 | 126.6 |
| Qwen3.8-27B GSQ-RCO IQ3_S | 44.5 | 44.5 | 57.9 | 121.4 | 151.3 |
| Ternary Bonsai 2.5 PTQ1_0 | 73.1 | 73.1 | 77.6 | 152.1 | 160.0 |

Two stages run one request at one device's rate. Tensor parallelism decodes 6 to 41% faster.

### Context cache and serving

A 2,779-token prompt sent twice to `ninfer-serve` reads 2,770 tokens from the context cache the
second time with the same answer. Requests with thinking on run beside requests with thinking off,
each with its own LoopCD weight. Greedy requests sent at once do not give the answers they give one
at a time, as for the base model: a batch sums in another order, and the arrival order sets the
batches ([determinism](performance.md#determinism)). Of four requests sent at once (three with
thinking off, one with it on), two to four answered otherwise than one at a time on each base with
the overlay at `T = 3`, and three of four on the official and IQ3_S artifacts without it (RTX 4090).

## Looped Qwen3.8-Flash-Next

Jason Titus's [Looped Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
(MIT) runs layers 16-31 of Qwen3.8-Flash-Next's 48 twice a token. Its `ckpt_final.safetensors`
(70,222,976 FP32 parameters) merges Alexey's RLVR adapter
([alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next),
version 3) with the release's own tuning on answers without thinking. NInfer runs it as the `loop`
component of a Flash-Next artifact. The transcription follows the release's code
([jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) at `176ba96`). The
converter also reads Alexey's adapter and the release's `v1` and `sft_v21_direct` checkpoints;
only `ckpt_final` was run.

### The Flash-Next adapter's mathematics

Flash-Next carries a hyper-connection stack of four 2,560-wide streams instead of one residual, and
the adapter works on the whole stack. With `T` passes over the core layers 16-31 (12 Gated DeltaNet
layers and 4 sparse attention layers):

1. The prelude, layers 0-15 with the n-gram embedding at layer 1, gives the anchor stack `a`. Pass 0
   runs the core unchanged and leaves the stack `m_0`.
2. Pass `p = 1 .. T-1` starts from
   `a + tanh(g_s) (n_s(m_{p-1}) rms(a) - a) + g_m B (A [n_s(m_{p-1}); n_a(a)])`, with the RMS norms
   and `rms(a)` per stream and `A` and `B` of rank 128 over the whole stack. Before each core layer
   the stack becomes `x + dk x + g B (A n(m_{p-1}))` (rank 128). Inside each core layer rank-16
   updates (alpha 32), each gated by `1 + pass[p-1] + rem[T-1-p]`, add to the Gated DeltaNet `qkv`,
   `z`, `a`, `b` and output projections, the sparse attention's query (with its output gate), key,
   value and output projections, the MoE router's logits before the softmax, and the shared
   expert's `gate`, `up` and `down` projections. The routed experts take no update; the router's
   update changes which of them a visit selects. Every gate and weight comes from the pass index and
   the passes remaining. The pass leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, RMS-matched to `m` over the whole
   stack. The adapter's weight is 0, so LoopCD runs only when `--loop-cd-omega` sets a weight.
4. The coda, layers 32-47; with `T > 1` layers 32-39 add ungated rank-16 updates to the same
   projections, router and shared expert.

`T = 1` is the base model. A token runs 48 + 16 (T - 1) visits, 64 at `T = 2`: the keys and values
of 16 sparse attention visits instead of 12, and 48 Gated DeltaNet states instead of 36. Every
visit of a layer reads that layer's experts through the same tables: device, host and disk experts,
the expert cache, its profile and the CPU share serve the passes as they serve the base model, and
the cache counts each visit's routes toward its stored layer. A visit with shared-expert updates
computes the shared expert beside the routed experts: the gate and up projections with their
updates in FP32, the activation in BF16, the down projection with its update in FP32. The adapter's
matrices stay FP32; the other updates accumulate in FP32 and add into the planes they update with
one rounding. The release's `dflash_bridges` tensors are a training loss and are not converted.

### The published Flash-Next overlay

[WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3](https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3)
holds `ckpt_final` as an overlay, `Looped-Qwen3.8-Flash-Next-adapter-ninfer-v3.ninfer`
(277,118,976 bytes, 0.26 GiB): every tensor FP32 as published, `passes: 2`, LoopCD off.
`--loop-adapter` attaches it to the published Q2_0, IQ3_S, UD-IQ2_XS and UD-IQ3_XXS artifacts
([Qwen3.8-Flash-Next](qwen3-8-flash-next.md)), which share the model's geometry; each keeps its
MTP block and DFlash2 drafter. The measurements [below](#flash-next-measurements) ran UD-IQ2_XS. The
Coder IQ1_M build refuses it: its router scores 256 experts a layer and the adapter's router updates
score 512. Edge0's latent experts refuse it too, and so does dense Qwen4, whose MLP blocks have no
router or shared expert for its updates; Qwen4-35B-A3B refuses it by its hyper-connection stack
(4 × 2048 values, the adapter's 4 × 2560).

### Converting the Flash-Next adapter

The recipe `loop_adapter` writes the overlay; `--model` names a directory with the model's
`config.json`, which gives the widths:

```bash
hf download sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
  --revision f20f46a4 --local-dir loop-flash-next
hf download Qwen/Qwen3.8-Flash-Next config.json --revision de4b8e4d --local-dir Qwen3.8-Flash-Next
python3 -m tools.convert --model Qwen3.8-Flash-Next --recipe loop_adapter --components loop \
  --source loop=loop-flash-next/ckpt_final.safetensors --device cpu \
  --name Looped-Qwen3.8-Flash-Next-adapter-ninfer-v3 \
  --out models/Looped-Qwen3.8-Flash-Next-adapter-ninfer-v3.ninfer
```

`--components ...,loop` beside `text` bakes the adapter into a model's artifact instead, as for the
27B; the qualification slice below is made that way.

### Running Flash-Next with the adapter

The options are those of [running](#running); the adapter's defaults are two passes and no LoopCD:

```bash
ninfer WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-v3 \
  --ngram-table WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3 \
  --loop-adapter WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3 --expert-residency host \
  --prompt "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b."
```

Everything else the base model does runs with the loop: prompt chunks and spans, decode and
verification of 1 to 64 requests, CUDA Graphs, every `--kv-dtype`, the context cache and its host
and disk tiers, perplexity and causal scoring, images and video, MTP, DFlash2, DSpine (no
Flash-Next DSpine drafter is published to run it) and context lookup, device, host and disk experts
with the CPU share, pipeline stages and tensor parallelism.
With `--loop-cd-omega` a request with thinking off runs without LoopCD, as for the 27B. Drafters
read the visits that leave the stored layers they were trained on: DFlash2's features after blocks
5, 15, 25, 35 and 45 take each block's last visit. Pipeline stages cut the stored layers outside
the core (a cut at layer 16 or before it, or at layer 32 or after it); the automatic plan keeps the
core on one device. Tensor parallelism divides each update with the projection it updates: the
rows of the Gated DeltaNet `qkv`, `z`, `a` and `b` updates and of the query, key and value updates
follow the rank's heads, the columns of the output updates its heads' inputs, and the shared
expert's updates its share of the shared expert; the entry, the mixers, the router update and
LoopCD run whole on every device.

### Flash-Next measurements

Two NVIDIA A40 (48 GB, 300 W, driver 595.112.07; Xeon Gold 6342), a CUDA 13.4 build of this
line, the UD-IQ2_XS artifact with the IQ4_NL n-gram table and the published overlay (or the same
adapter converted under another name, which gives the same tokens), December 2, 2026.

**Against an FP64 reference.** [`tools/reference/qwen4_exp_loop.py`](../tools/reference/qwen4_exp_loop.py)
transcribes the release's looped forward in FP64 over the BF16 checkpoint's weights and the
adapter's FP32 tensors. The slice: layers 2-5 of `Qwen/Qwen3.8-Flash-Next` (revision `de4b8e4d`)
with the embedding, the final mixer and the head; core layers 3-4 take the adapter's layers 19 and
20, layer 5 its coda layer 32 (`qwen4_exp_loop remap`), the entry is the adapter's own. Its 501
targets are the first 2,000 bytes of WikiText `00.txt`, one window, BF16 KV. Mean NLL:

| Run | FP64 reference | NInfer, BF16 weights | Difference | NInfer, official recipe |
|---|---:|---:|---:|---:|
| `T = 1` | 13.114936 | 13.111069 | -0.0295% | 13.083785 |
| `T = 2` | 13.097986 | 13.095267 | -0.0208% | 13.075208 |
| `T = 3` | 13.112383 | 13.111707 | -0.0052% | 13.088386 |
| `T = 3`, LoopCD 0.15, `prev` | 13.113014 | 13.112447 | -0.0043% | 13.088755 |
| `T = 3`, LoopCD 0.15, `first` | 13.112310 | 13.111908 | -0.0031% | 13.089196 |

With the checkpoint's BF16 weights, the second pass lowers the NLL by 0.015802 against the
reference's 0.016950, and LoopCD with `prev` raises it by 0.000740 against 0.000631. From `T = 1`
to `T = 3` NInfer rises 0.000638 where the reference falls 0.002553, a change smaller than NInfer's
distance from the reference at `T = 1`. The official recipe's Q4, Q5 and Q8 weights move every
pass count by 0.023-0.031.

**Perplexity of the whole model**: the first 40 KB of WikiText `00.txt`, 9,450 scored tokens in
windows of 4,096 with a stride of 2,048, `int8` KV:

| Run | Mean NLL | Scored tokens/s |
|---|---:|---:|
| Base, host experts, one A40 | 0.676089 | 822 |
| Overlay, `T = 1`, host experts | 0.676089 (identical) | 838 |
| Overlay, `T = 2`, host experts | 0.760857 | 594 |
| Overlay, `T = 2`, disk experts | 0.760857 (identical) | 334 |
| Overlay, `T = 2`, two pipeline stages, device experts | 0.760857 (identical) | 670 |
| Overlay, `T = 2`, tensor parallelism over two | 0.762241 | 696 |
| Base, tensor parallelism over two | 0.677953 | 950 |

The second pass raises the WikiText NLL by 0.0848 nats a token (12.5%). Whether the BF16 model
shows the same rise was not measured; the slice above, which runs the same arithmetic, follows the
reference at every pass count. Tensor parallelism sums the devices' parts in another order: +0.18%
at `T = 2`, +0.28% for the base.

**KV formats** on the official-recipe slice at `T = 2` (mean NLL, 501 targets): `fp16` 13.074211,
`int8` 13.075547, `fp8` 13.074265, `rk8v4` 13.066367, `rk4v4` 13.068585, `rk4v4-e8` 13.074828,
`rk2v4-e8` 13.055038, `nvfp4` 13.071925, `k8v4` 13.080288, `bf16p` 13.075208 (the same as BF16 KV).

**Engine checks** (`ninfer_qwen4_exp_engine_real`, the overlay at `T = 2`, two pipeline stages):
MTP with 1, 4, 8 and 15 drafts against decoding without drafts, rounds of several requests, the
context cache with its disk tier restored after a restart, a shared prefix and tensor parallelism
passed; with 15 drafts one answer departed from decoding without them at token 91 and one row of
a batch of three from the same request alone. With `T = 1` the overlay gives the base model's tokens
and log probabilities. With three passes and LoopCD 0.15, a request with thinking on changes its log
probabilities; one with thinking off is unchanged alone, beside it in a batch and in the context
cache, where it resumes from no state LoopCD computed and 19 tokens from its own, with the log
probabilities of a cold start. Seeded sampling repeated 20 times, draft confidence
floors, the CPU share of host experts and image prompts in the context cache (a follow-up resumes
258 of its 265 tokens after a restart) passed too. An image and a video in one prompt (1,615 tokens,
[`mixed_image_video.json`](../examples/cli/messages/mixed_image_video.json)) gave the same answer at
`T = 1` and `T = 2`.

**Speed**, 256 greedy tokens after a code prompt, one request, decode tok/s:

| Configuration | `T = 1` | `T = 2` | `T = 2` / `T = 1` |
|---|---:|---:|---:|
| Tensor parallelism over two, device experts, no drafts | 85.0 | 58.6 | 0.69 |
| Tensor parallelism, MTP, 3 drafts | 132.5 | 96.7 | 0.73 |
| Tensor parallelism, DFlash2, 4 drafts | 131.8 | 98.7 | 0.75 |
| Two pipeline stages, device experts, no drafts | 67.9 | 48.0 | 0.71 |
| One A40, host experts, DFlash2 by default (4 drafts) | 115.3 | 90.8 | 0.79 |
| One A40, host experts, `--expert-dma-share 0.5` | | 93.7 | |

Each drafted answer is the answer without drafts at the same pass count, the CPU share's the host
experts' and the stages' the one device's, byte for byte. MTP accepted 75.6% of its drafts at
`T = 1` and 73.8% at `T = 2`, DFlash2 64.8% at both. A token runs 64 visits at `T = 2` against 48
(0.75).

**Memory** at a context of 4,096, one request: on one A40 with host experts the sequence state
grows from 252 to 323 MiB, the workspace from 1,388 to 1,810 MiB and the CUDA Graphs from 106 to
136 MiB, and the expert cache gives up 570 MiB (37,755 to 37,185 MiB); under tensor parallelism the
state grows from 219 to 292 MiB and the workspace from 1,920 to 2,272 MiB; over two stages from
212 to 283 MiB and from 1,347 to 1,435 MiB.

Not run with the adapter: answer quality (AIME and the like), context lookup, more than eight
requests at once, the Q2_0, IQ3_S and UD-IQ3_XXS artifacts, and cards other than the A40 (`sm_86`).

## Looped DeepSeek-V4.1

Jason Titus's [Looped DeepSeek-V4.1-Flash](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)
([sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash),
revision `fd4a6945`, MIT) runs blocks 24-35 of DeepSeek-V4.1-Flash-1017's 40 again a token. The
adapter (35,405,824 FP32 parameters) comes as kforge's sushi export (`sushi-dsv41-loop-v1`): the
repository's root holds checkpoint `r5a-000300`, which the release runs on full-precision weights
with two passes and no LoopCD; `checkpoints/` adds `r5a-000250`, which it runs on Sushi's 1.75-bit
STQ pack with two passes and LoopCD 0.3, and `r5a-000225` and `r4bp-000200`. NInfer runs such an
adapter as the `loop` component of a [DeepSeek-V4.1](deepseek-v41.md) artifact. The transcription
follows the release's vLLM plugin (`vllm_loop/dsv41_loop`: `plugin.py` and `math_ops.py`) and
Sushi's looped decoder ([beamivalice/sushi#280](https://github.com/beamivalice/sushi/pull/280)).

### The DeepSeek-V4.1 adapter's mathematics

DeepSeek-V4.1 carries four hyper-connection streams of 5,120, and each sublayer collapses them
with the pre mix of the sublayer before it ([DeepSeek-V4.1](deepseek-v41.md#what-runs)). With `T`
passes over the core blocks 24-35:

1. The prelude, blocks 0-23 with the Engram at blocks 1 and 14 and the compressed caches that
   block 20 writes last, gives the anchor streams `a` and the FFN pre mix of block 23. Pass 0 runs
   the core unchanged and leaves `m_0`.
2. Pass `p = 1 .. T-1` starts from
   `a + tanh(g_s) (n(m_{p-1}) rms(a) / rms(n(m_{p-1})) - a) + g_m B (A [n(m_{p-1}); n(a)])` per
   stream: `n(x) = x / rms(x)` and `rms` over the stream's 5,120 values (epsilon 1e-6), `A` (10,240
   by 128) and `B` (128 by 5,120) one projection every stream shares, `g_s` and `g_m` a row of
   5,120 per stream; entry `p` of the two trained ones (`min(p, 2)`). Its first block collapses the
   streams with the anchor's pre mix. Inside each core block rank-16 updates (alpha 32, the factor
   2) add to the attention's query latent and key/value projections before their norms, the query
   projection before its rotation, each of the eight groups of the grouped output projection, the
   output projection, and the shared expert's gate, up and down projections. The routed experts
   and the router take no update. Each pass's window attention reads its own pass's latents, and
   blocks 24, 28 and 32 select the compressed positions from their own pass's queries. The pass
   leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, RMS-matched to `m` per stream,
   `m_ref` the pass before the last (`prev`) or the first (`first`). The coda's first block
   collapses the streams with the last pass's pre mix.
4. The coda, blocks 36-39; with `T > 1` they add the same updates (their own).

`T = 1` is the base model. A token runs 40 + 12 (T - 1) visits, 52 at `T = 2`, each core visit with
window latents of its own: 12 window rings more a sequence for each pass past the first (a ring
holds 256 positions), and the compressed caches stay as many as without the adapter. Every visit
of a block reads that block's experts through the same tables: host and disk experts, the expert
cache, its profile, the CPU share and expert parallelism serve the passes as they serve the base
model, and the cache counts each visit's routes toward its stored block. The adapter's matrices
stay FP32. The updates add their FP32 sums into the projections' FP32 outputs where the model keeps
them (the query latent and key/value, the grouped output, the output, the shared expert), and into
the BF16 queries with one rounding; each reads its projection's own input before a guard of the
GGUF products scales it, and the grouped output's updates read it as the products do, rounded to
FP8 as the release's model rounds it (the vLLM plugin feeds them the unrounded output). The release
computes the entry and LoopCD in FP32 and rounds the streams to BF16, where NInfer keeps its FP32
streams.

### The published DeepSeek-V4.1 overlays

[WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3)
holds two checkpoints as overlays, every tensor FP32 as published (141,725,696 bytes, 0.13 GiB
each):

| File | Checkpoint | Defaults |
|---|---|---|
| `Looped-DeepSeek-V4.1-Flash-r5a-000300-adapter-ninfer-v3.ninfer` | the repository's root, `r5a-000300` | two passes, no LoopCD |
| `Looped-DeepSeek-V4.1-Flash-r5a-000250-adapter-ninfer-v3.ninfer` | `checkpoints/r5a-000250` | two passes, LoopCD 0.3 against the previous pass |

`--loop-adapter` attaches either to the published IQ1_M and Coder IQ2_XXS artifacts
([DeepSeek-V4.1](deepseek-v41.md#running)); the overlays change no routed expert, so the Coder's
pruned experts take them as well. The [measurements](#deepseek-v41-measurements) ran the IQ1_M
artifact.

### Converting the DeepSeek-V4.1 adapter

The recipe `loop_adapter` reads the export's directory: `loop.json`, `entry.safetensors`, `core/`
and `coda/`, each file checked against the digests `loop.json` records. `--model` names a
directory with DeepSeek-V4.1's `config.json`. The export records no run settings: the release's
README names them per checkpoint, and `--loop-passes`, `--loop-cd-omega` and `--loop-cd-ref` set the
overlay's defaults (two passes, no LoopCD, `prev` when not given):

```bash
hf download sliderforthewin/Looped-DeepSeek-V4.1-Flash --revision fd4a69459657a8198257ce1c171ab2e52b606562 \
  --include 'loop.json' 'entry.safetensors' 'core/*' 'coda/*' 'checkpoints/r5a-000250/*' \
  --local-dir loop-dsv41
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 config.json --local-dir DeepSeek-V4.1-Flash-1017
python3 -m tools.convert --model DeepSeek-V4.1-Flash-1017 --recipe loop_adapter --components loop \
  --source loop=loop-dsv41 --device cpu --name Looped-DeepSeek-V4.1-Flash-r5a-000300-adapter-ninfer-v3 \
  --out models/Looped-DeepSeek-V4.1-Flash-r5a-000300-adapter-ninfer-v3.ninfer
python3 -m tools.convert --model DeepSeek-V4.1-Flash-1017 --recipe loop_adapter --components loop \
  --source loop=loop-dsv41/checkpoints/r5a-000250 --loop-cd-omega 0.3 --device cpu \
  --name Looped-DeepSeek-V4.1-Flash-r5a-000250-adapter-ninfer-v3 \
  --out models/Looped-DeepSeek-V4.1-Flash-r5a-000250-adapter-ninfer-v3.ninfer
```

The converter refuses an export the engine cannot run: a control export (its adapters at one
pass), updates of the routed experts, a core that writes compressed caches or does not start at an
index source, and another stream or group geometry.

### Running DeepSeek-V4.1 with the adapter

The options are those of [running](#running). The overlay's LoopCD weight applies from two passes
on (`--loop-cd-omega auto`), as the release runs its 1.75-bit recipe; a request with thinking off
runs without LoopCD, as Sushi's does:

```bash
M=WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3
A=WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3
ninfer $M --ngram-table WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3 --expert-residency host \
  --loop-adapter $A:Looped-DeepSeek-V4.1-Flash-r5a-000250-adapter-ninfer-v3.ninfer \
  --prompt "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b."
```

Everything else the base model does runs with the loop: prompt chunks and spans, the prefill tail
(the decoder blocks' visits reach 12 (T - 1) windows further back: 3,938 rows at `T = 2` against
2,414), decode and verification of 1 to 64 requests, shared prompt passes, CUDA Graphs, the context
cache with its host and disk tiers, perplexity and causal scoring, images, the DSpark drafter (it
taps blocks 37-39 in the coda, after the passes), DSpine and context lookup, host and disk experts
with the CPU share, and expert parallelism over several devices (the adapter on the first, with the
attention). DeepSeek-V4.1 has no pipeline stages.

### DeepSeek-V4.1 measurements

One RTX 4090 (450 W) on a host whose container may use 80 GiB of memory, December 2, 2026: the IQ1_M
artifact with the Engram table, BF16 KV, host experts with 56,092 MiB of them pinned and the other
53,156 MiB read from the artifact's files (`--expert-host-mib 57344`). Every prompt step and decode
call reads the experts it misses from disk, so the rates below are those of this host, not of the
card; the base model's rates with every expert pinned are in [DeepSeek-V4.1](deepseek-v41.md#measurements).

**The real-artifact test** (`ninfer_deepseek_v41_loop_real_test`, `r5a-000300` and an overlay of zero
entry gates and up matrices) passed its 17 checks: one pass of the adapter and two and three passes of
the zero overlay give the base model's logits bit for bit; graphs and eager execution, a restored
snapshot and a verification's rows give the decode steps' logits bit for bit; the exact prefill
tail runs 3,938 of a 5,200-token prompt's rows and gives the full prompt's logits; a sequence with
LoopCD off gives the logits of the adapter without LoopCD; and through the Engine a prompt with
thinking off runs without LoopCD, alone and after a LoopCD state in the context cache, which it
does not resume from.

**Against an FP64 reference.** [`tools/reference/deepseek_v41_loop.py`](../tools/reference/deepseek_v41_loop.py)
transcribes the release's looped forward in FP64 over the GGUF's exactly decoded blocks and
`r5a-000300`'s FP32 tensors read from the release's export, with the release's FP8 and FP4
attention roundings and without the Engram table on both sides. Its 81 targets are the first 360
bytes of WikiText `00.txt` after the BOS; NInfer's per-token NLLs come from the Engine's causal
scoring (`Engine::score_tokens`). The IQ1 products, which take their activations as q8_1 blocks,
put NInfer's per-token NLL 0.126 nats from the reference on average at `T = 1` (mean 2.975718
against 2.966969, +0.29%), more than the loop's mean effect, so the comparison is of each change
token by token:

| Change | Reference, mean NLL change | NInfer | Per-token correlation |
|---|---:|---:|---:|
| `T = 2` against `T = 1` | -0.033914 | -0.024674 | 0.908 |
| `T = 3` against `T = 1` | -0.027482 | -0.028019 | 0.916 |
| LoopCD 0.3, `prev`, at `T = 2` | -0.002281 | +0.012441 | 0.276 |
| LoopCD 2, `prev`, at `T = 2` | +0.018258 | +0.015065 | 0.853 |
| LoopCD 2, `first`, at `T = 3` | +0.017702 | -0.022280 | 0.919 |
| LoopCD 2, `prev`, at `T = 3` | +0.020371 | -0.018257 | 0.353 |

The passes follow the reference token by token. LoopCD 0.3 moves a token's NLL by 0.05 nats (the
reference's standard deviation), below the IQ1 noise, so the check runs LoopCD at 2 as well. At
`T = 2` its mean change matches; at `T = 3` both references move NInfer's mean NLL 0.038-0.040 nats
below the reference's while the tokens follow it (correlation 0.919 against the first pass; 0.353
against the previous one, whose change is 2.6 times smaller in the reference). Whether the
extrapolation, which multiplies the last pass's deviation by three, accounts for that offset was
not established. Neither published overlay runs LoopCD at three passes by default.

**Perplexity**, one 2,048-token window of WikiText `00.txt` (`--disjoint`, 2,047 scored tokens):

| Run | Mean NLL | Perplexity | Against the base |
|---|---:|---:|---:|
| Base model | 0.861846 | 2.3675 | |
| `r5a-000300`, `T = 1` | 0.861846 (identical) | 2.3675 | 0 |
| `r5a-000300`, `T = 2` | 0.824215 | 2.2801 | -4.37% |
| `r5a-000300`, `T = 2`, LoopCD 0.3 | 0.822785 | 2.2768 | -4.53% |
| `r5a-000300`, `T = 3` | 0.825329 | 2.2826 | -4.24% |
| `r5a-000250`, its defaults (`T = 2`, LoopCD 0.3) | 0.818460 | 2.2670 | -5.03% |

A third pass, which the adapter was not trained for (`T = 3` reuses the second entry), keeps most of
the second pass's gain. `r5a-000300` at `T = 2` with disk experts gives the host experts' NLL bit
for bit, and so does `r5a-000250` from the published repository (`OWNER/REPO:FILE`) against the
converted file. Scoring took 142-157 s a run, bound by the expert reads.

**Decode**, 256 greedy tokens after a 33-token code prompt with thinking off (`ninfer`):

| Run | Decode tok/s | DSpark acceptance |
|---|---:|---|
| Base model | 5.3 | |
| Base model, DSpark | 5.6 | 76.4%, 3.94 tokens a round |
| `r5a-000300`, `T = 2` | 4.7 | |
| `r5a-000300`, `T = 2`, DSpark | 4.7 | 74.8%, 3.79 tokens a round |

DSpark's answers equal the answers without drafts byte for byte, for the base model and for the
loop. With the adapter at `T = 2` the device holds a 1,636 MiB workspace instead of 1,316 MiB, the
latent caches grow from 14 to 17 MiB at most, and the expert cache takes 6,236 MiB (876 slots)
instead of 6,694 MiB (940).

Not run with the adapter: answer quality (AIME and the like), the Coder IQ2_XXS artifact, a card
other than the RTX 4090, every expert pinned, expert parallelism over several devices, images,
DSpine, context lookup, and more than two sequences at once.
