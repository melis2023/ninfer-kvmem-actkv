# Looped Flash-Next

Set passes and choose a launch profile for Flash-Next.

[Return to Looped Qwen3.8 and loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)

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

[WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-all)
holds `ckpt_final` as an overlay, `Looped-Qwen3.8-Flash-Next-adapter-ninfer-v3.ninfer`
(277,118,976 bytes, 0.26 GiB): every tensor FP32 as published, `passes: 2`, LoopCD off.
`--loop-adapter` attaches it to the published Q2_0, IQ3_S, UD-IQ2_XS and UD-IQ3_XXS artifacts
([Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)), which share the model's geometry; each keeps its
MTP block and DFlash2 drafter. The measurements [below](#flash-next-measurements) ran UD-IQ2_XS. The
Coder IQ1_M build refuses it: its router scores 256 experts a layer and the adapter's router updates
score 512. Edge0's latent experts refuse it too, and so does dense Qwen4, whose MLP blocks have no
router or shared expert for its updates; Qwen4-35B-A3B refuses it by its hyper-connection stack
(4 × 2048 values, the adapter's 4 × 2560) and takes an adapter of its own
([Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b)).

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

The options are those of [running](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running); the adapter's defaults are two passes and no LoopCD. The
smaller IQ4_NL table is for machines short of disk space
([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)):

```bash
hf download WaveCut/Edge0-ngram-table-FP8-NInfer-all Edge0-ngram-table-FP8-ninfer-v3.ninfer --local-dir models
ninfer WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-all \
  --ngram-table models/Edge0-ngram-table-FP8-ninfer-v3.ninfer \
  --loop-adapter WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-all --expert-residency host \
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
