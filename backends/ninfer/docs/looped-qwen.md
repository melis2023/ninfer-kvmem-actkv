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

Jason Titus's adapters for Qwen3.8-Flash-Next, Qwen4-35B-A3B and DeepSeek-V4.1-Flash run the same
way, as the `loop` component of a Flash-Next, Qwen4-35B-A3B or DeepSeek-V4.1 artifact
([Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next),
[Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b), [Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41)).

Inkling 2 Mini, a looped model of its own family, takes LoopCD-Hidden and LoopCD-Logits as options
([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-hidden)); an adapter takes LoopCD-Hidden only
([LoopCD-Logits](#loopcd-logits)).

| Reference | Use this page to |
|---|---|
| [Looped Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html) | Set passes and choose a launch profile for Flash-Next. |
| [Looped Qwen4](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html) | Match the adapter to Qwen4-35B-A3B and compare pass counts. |
| [Looped DeepSeek](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html) | Run repeated core blocks on DeepSeek-V4.1. |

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

[WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-all)
holds the v3.1 adapter as an overlay, `Looped-Qwen3.8-27B-v3.1.2-adapter-ninfer-v3.ninfer` (251,566,080
bytes, 0.23 GiB): every tensor FP32 as published, `passes: 3`, LoopCD omega 0.15 against the previous
pass. `--loop-adapter` attaches it to any of these artifacts:

| Base artifact | Weights | Its drafters, kept with the loop |
|---|---|---|
| [Official Qwen3.8-27B](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | the official groupwise-int recipe (Q4/Q5) | Qwen3.8-27B's MTP head, z-lab's DFlash2, proposal head |
| [Qwen3.8-27B GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-all) | ISTA-DASLab's GGUF blocks | ISTA-DASLab's Q6_K MTP head, z-lab's DFlash2, proposal head |
| [Ternary Bonsai 2.5 27B PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-all) | PrismML's PTQ1_0 blocks | PrismML's MTP head, proposal head |
| [Ternary Bonsai 2.5 27B PQ2_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-all) | PrismML's PQ2_0 as `t2_g128_fp16` | PrismML's MTP head, proposal head |
| [Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-all) | PrismML's PQ2_0 as `t2_g128_fp16` | ProCreations' MTP head and DFlash2, proposal head |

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
([weight conversion](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html)):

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
[weight conversion](https://iamwavecut.github.io/ninfer-all/docs/model-conversion.html#ternary-bonsai-2-and-25-27b).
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
ninfer neroued/Qwen3.8-27B-NInfer --loop-adapter WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-all \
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
([LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits)). LoopCD-Logits would run the coda, layers 40-63, a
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
repository's [evaluation coordinator](https://iamwavecut.github.io/ninfer-all/eval/), November 30, 2026:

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
  ([determinism](https://iamwavecut.github.io/ninfer-all/docs/performance.html#determinism)).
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

Two stages decode one request at one device's rate. Tensor parallelism decodes 6 to 41% faster.

### Context cache and serving

A 2,779-token prompt sent twice to `ninfer-serve` reads 2,770 tokens from the context cache the
second time with the same answer. Requests with thinking on run beside requests with thinking off,
each with its own LoopCD weight. Greedy requests sent at once do not give the answers they give one
at a time, as for the base model: a batch sums in another order, and the arrival order sets the
batches ([determinism](https://iamwavecut.github.io/ninfer-all/docs/performance.html#determinism)). Of four requests sent at once (three with
thinking off, one with it on), two to four answered otherwise than one at a time on each base with
the overlay at `T = 3`, and three of four on the official and IQ3_S artifacts without it (RTX 4090).
