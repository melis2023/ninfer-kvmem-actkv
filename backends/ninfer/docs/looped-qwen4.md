# Looped Qwen4

Match the adapter to Qwen4-35B-A3B and compare pass counts.

[Return to Looped Qwen3.8 and loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)

## Looped Qwen4-35B-A3B

Jason Titus's [Looped Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(revision `7b08957d`, MIT) runs layers 12-27 of Qwen4-35B-A3B's 40 three times a token. Its
`ckpt_best.safetensors` (26,133,120 FP32 parameters) is the release's step-40 checkpoint, in which
every low-rank update of a layer's projections has a zero `B` matrix: the adapter that runs is the
entry and four cross-pass mixers (12,812,288 parameters). NInfer runs it as the `loop` component
of a [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) artifact, with the Flash-Next adapter's code and one new
rule, the adapter's deltas scaled to the streams they update. The transcription follows the
release's code ([jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) at
`8288d80`). The converter also reads the release's `ckpt_best_alesha_v3.safetensors` and writes the
same tensors from it.

### The A3B adapter's mathematics

Qwen4-35B-A3B carries a hyper-connection stack of four 2,048-wide streams; its 40 layers are ten
groups of three Gated DeltaNet layers and one sparse attention layer. With `T` passes over the core
layers 12-27:

1. The prelude, layers 0-11 with the n-gram embedding at layer 1, gives the anchor stack `a`. Pass 0
   runs the core unchanged and leaves the stack `m_0`.
2. Pass `p = 1 .. T-1` starts from
   `a + tanh(g_s) (match(n_s(m_{p-1}), a) - a) + tanh(g_m) match(B (A [n_s(m_{p-1}); n_a(a)]), a)`,
   where `match(x, y)` scales each stream of `x` to the RMS of that stream of `y`. Before each
   sparse attention layer of the core (layers 15, 19, 23 and 27) the stack becomes
   `x + tanh(dk) x + tanh(g) match(B (A n(m_{p-1})), x)`. The norms are RMS norms per stream, `A`
   and `B` have rank 128 over the whole stack, and every gate comes from the pass index and the
   passes remaining. The pass leaves `m_p`.
3. LoopCD-Hidden before the coda: `h = m + omega (m - m_ref)`, each stream RMS-matched to the same
   stream of `m`. The adapter's weight is 0, so LoopCD runs only when `--loop-cd-omega` sets a
   weight; its reference is the first pass.
4. The coda, layers 28-39, runs the base model's weights.

The Flash-Next adapter adds its deltas as `g_m d` and `dk x + g d`. Here (`delta_rms_match` in the
release's metadata, `delta_scale: rms_match` in the artifact's loop config) a delta has the size of
the stream it updates, and its gate, through `tanh`, gives its share.

`T = 1` is the base model. A token runs 40 + 16 (T - 1) visits, 72 at `T = 3`: the keys and values
of 18 sparse attention visits instead of 10, and 54 Gated DeltaNet states instead of 30. No visit
changes a layer's projections, router or shared expert, so every visit runs the base model's
kernels on that layer's weights, and device, host and disk experts, the expert cache and the CPU
share serve the passes as they serve the base model. The adapter's matrices stay FP32, and the
stack they update is FP32.

The checkpoint also stores rank-16 updates of the core's and the first eight coda layers'
projections, routers and shared experts: 684 tensors, 13,320,832 parameters. Each update's `B`
matrix is zero, so it adds exact zeros, and the converter leaves such an update out, as the
release's own exports for Sushi and MLX do. A checkpoint of this layout with a nonzero update
converts with it and runs it as the Flash-Next adapter's updates run
([mathematics](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#the-flash-next-adapters-mathematics)).

### The published A3B overlay

[WaveCut/Looped-Qwen4-35B-A3B-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-Qwen4-35B-A3B-Adapter-NInfer-all)
holds `ckpt_best` as an overlay, `Looped-Qwen4-35B-A3B-adapter-ninfer-v3.ninfer` (51,261,440 bytes,
0.05 GiB): the entry's and the mixers' 46 tensors, FP32 as published, `passes: 3`, LoopCD off.
`--loop-adapter` attaches it to the published UD-IQ1_S, UD-IQ4_XS, UD-Q4_K_M and Q8_0 artifacts
([Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#published-artifacts)); each keeps its MTP block, proposal head
and Vision tower. The measurements [below](#a3b-measurements) ran UD-IQ4_XS. A Flash-Next artifact
refuses the overlay by its hyper-connection stack (4 × 2560 values, the adapter's 4 × 2048).

### Converting the A3B adapter

```bash
hf download sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best.safetensors ckpt_best.json \
  --revision 7b08957d --local-dir loop-a3b
hf download Qwen/Qwen4-35B-A3B config.json --revision 849378c8 --local-dir Qwen4-35B-A3B
python3 -m tools.convert --model Qwen4-35B-A3B --recipe loop_adapter --components loop \
  --source loop=loop-a3b/ckpt_best.safetensors --device cpu \
  --name Looped-Qwen4-35B-A3B-adapter-ninfer-v3 \
  --out models/Looped-Qwen4-35B-A3B-adapter-ninfer-v3.ninfer
```

`--components ...,loop` beside `text` bakes the adapter into a model's artifact instead; the
qualification slice below is made that way.

### Running Qwen4-35B-A3B with the adapter

The options are those of [running](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running); the adapter's defaults are three passes and no
LoopCD, and `--loop-cd-ref` is `first` unless set. The smaller Q8_0 and IQ4_NL tables are for machines
short of disk space ([which table to use](https://iamwavecut.github.io/ninfer-all/docs/flash-tables.html#which-table-to-use)):

```bash
hf download WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all \
  Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer --local-dir models
ninfer WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all \
  --ngram-table models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --loop-adapter WaveCut/Looped-Qwen4-35B-A3B-Adapter-NInfer-all --expert-residency host \
  --prompt "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b."
```

The loop runs through the Flash-Next family's code, so what
[Flash-Next runs with its adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#running-flash-next-with-the-adapter) applies: the base model's
prompt and decode paths, drafters, expert placements, context cache, pipeline stages (cut at layer
12 or before it, or at layer 28 or after it) and tensor parallelism, with the entry, the mixers and
LoopCD whole on every device. [A3B measurements](#a3b-measurements) lists what was run.

### A3B measurements

Two NVIDIA GeForce RTX 3090 (24 GB, 390 W, their default limit; driver 580.178.04; Ryzen 9 9900X;
the second card on a PCIe 3.0 x4 link), a CUDA 13.4.3 build of this line, the UD-IQ4_XS artifact
with the IQ4_NL n-gram table and the published overlay, December 5, 2026. The overlay converted on
that host holds the published file's payload byte for byte, and the engine loaded the published
file by its repository name with the same answer.

**Op tests.** `ninfer_loop_test` compares the entry and a pass's four mixers with matched deltas
against FP64 oracles at this adapter's shapes (four streams of 2,048, rank 128) on 1, 9, 64 and 70
columns and with shut gates, and small shapes on up to 600 columns, beside the Flash-Next cases;
it passed.

**Against an FP64 reference.** [`tools/reference/qwen4_exp_loop.py`](../tools/reference/qwen4_exp_loop.py)
transcribes the release's looped forward in FP64 over the BF16 checkpoint's weights and the
adapter's FP32 tensors. The slice: layers 2-5 of `Qwen/Qwen4-35B-A3B` (revision `849378c8`) with
the embedding, the final mixer and the head; core layers 3-4 take the adapter's layers 15 and 16
with layer 19's mixer before layer 4, layer 5 is the coda layer 28, and the entry is the adapter's
own, so the slice runs the entry and two mixers. Its 501 targets are the first 2,000 bytes of
WikiText `00.txt`, one window, BF16 KV. Mean NLL:

| Run | FP64 reference | NInfer, BF16 weights | Difference | NInfer, official recipe |
|---|---:|---:|---:|---:|
| `T = 1` | 12.124053 | 12.115247 | -0.0726% | 12.133997 |
| `T = 2` | 12.108197 | 12.104625 | -0.0295% | 12.110130 |
| `T = 3` | 12.106533 | 12.102362 | -0.0345% | 12.110727 |
| `T = 3`, LoopCD 0.15, `prev` | 12.105554 | 12.102672 | -0.0238% | 12.110453 |
| `T = 3`, LoopCD 0.15, `first` | 12.106277 | 12.102035 | -0.0350% | 12.108377 |

With the checkpoint's BF16 weights the second pass lowers the NLL by 0.010622 against the
reference's 0.015856, and three passes by 0.012885 against 0.017520. LoopCD with `first` lowers it
by 0.000327 against 0.000256; with `prev` NInfer rises 0.000310 where the reference falls
0.000979. Each of these gaps is smaller than NInfer's distance from the reference at `T = 1`
(0.008806), the base model without a loop. The adapter's gates are small (`|tanh g|` up to 0.036),
so this table bounds an error of the loop loosely.

**A stress adapter** bounds it tighter. The same slice adapter with seeded noise on every gate
(standard deviation 0.1) and on every low-rank update's `B` matrix (0.01), converted with rank-16
updates of the projections, routers and shared experts, changes the slice's NLL by 0.24 to 0.35:

| Run | FP64 reference | NInfer, BF16 weights | Difference | Q8_0 blocks, one device | Q8_0 blocks, two tensor-parallel ranks |
|---|---:|---:|---:|---:|---:|
| `T = 1` | 12.124053 | 12.115247 | -0.0726% | 12.108172 | 12.123723 |
| `T = 2` | 11.775122 | 11.778722 | +0.0306% | 11.777284 | 11.786870 |
| `T = 3` | 11.881233 | 11.892764 | +0.0971% | 11.874457 | 11.875824 |
| `T = 3`, LoopCD 0.15, `first` | 11.854140 | 11.872038 | +0.1510% | 11.853112 | 11.853306 |

The second pass lowers the NLL by 0.336525 against the reference's 0.348931, and the third raises
it again by 0.114042 against 0.106111. At three passes the BF16 slice is 0.0115 above the reference
and the Q8_0 slice 0.0068 below it. Two pipeline stages give the one device's NLL at `T = 3` for
both slices, digit for digit. This is the check of a checkpoint whose updates are not zero; the
published adapter has none.

**Perplexity of the whole model**: the first 40 KB of WikiText `00.txt`, 9,450 scored tokens in
windows of 4,096 with a stride of 2,048, `int8` KV:

| Run | Mean NLL | Scored tokens/s |
|---|---:|---:|
| Base, host experts, one RTX 3090 | 1.882633 | 454 (the host's first run) |
| Overlay, `T = 1`, host experts | 1.882633 (identical) | 1,733 |
| Overlay, `T = 2`, host experts | 1.882326 | 1,292 |
| Overlay, `T = 3`, host experts | 1.880099 | 1,031 |
| Overlay, `T = 3`, disk experts | 1.880099 (identical) | 817 |
| Overlay, `T = 3`, two pipeline stages, device experts | 1.880099 (identical) | 1,160 |
| Overlay, `T = 3`, `--loop-cd-omega 0.15`, host experts | 1.880973 | 1,036 |
| Base, tensor parallelism over two, `--tensor-split 1,1` | 1.883384 | 1,043 |
| Overlay, `T = 1`, tensor parallelism, `--tensor-split 1,1` | 1.883384 (identical) | 1,043 |
| Overlay, `T = 2`, tensor parallelism, experts 128 and 128 | 1.881886 | 740 |
| Overlay, `T = 3`, tensor parallelism, `--tensor-split 1,1` | 1.882374 | 575 |

Two passes lower the WikiText NLL of UD-IQ4_XS by 0.000306 nats a token (0.016%) and three by
0.002534 (0.13%); LoopCD at 0.15 gives 0.000874 of that back. The release reports 0.16205, 0.15474
and 0.15450 on its own evaluation text with the FP8 model; whether the BF16 model shows the gain on
WikiText was not measured. Tensor parallelism sums the devices' parts in another order: +0.04% for
the base and +0.12% at `T = 3`, where three passes lower its NLL by 0.001011. Its automatic split
moved one expert between the devices on one start (127 and 129), and the NLL at `T = 1` with it to
1.879282, 0.0041 from the base's: under tensor parallelism the division changes the NLL by more
than the adapter does, so the pass counts are compared there at one division.

**Engine checks** (`ninfer_qwen4_exp_engine_real`, the overlay at `T = 3`, two pipeline stages):
MTP with 1, 4, 8 and 15 drafts against decoding without drafts, the context cache against a cold
start and with its disk tier restored after a restart, a shared prefix, a run without the n-gram
table and tensor parallelism passed with no failure and no answer that departed from decoding
without drafts; with 4 and with 8 drafts one row of a batch differed from the same request alone.
With `T = 1` the overlay gives the base model's tokens and log probabilities, and three passes
change them. With LoopCD 0.15 a request with thinking on changes its log probabilities and keeps
its five content tokens, and a request that resumes 32 tokens from the context cache answers as a
cold start does.

**Speed** on the first card, 256 greedy tokens after a code prompt (37 tokens), one request, a
context of 4,096, decode tok/s, each the mean of two runs that differ by 0.6% at most unless both
are given:

| Configuration | Base | Overlay, `T = 1` | `T = 3` | `T = 3` / base |
|---|---:|---:|---:|---:|
| Device experts, no drafts | 168.8 | 169.4 | 95.1 | 0.56 |
| Device experts, MTP, 2 drafts (`--spec mtp`) | 236.1 | 236.3 | 154.8 | 0.66 |
| Device experts, RadixArk's DFlash2, 4 drafts, floor 0.7 | 246.5, 282.5 | | 181.3, 193.4 | 0.68 to 0.74 |
| Host experts, MTP, 3 drafts (`--spec mtp`) | 161.4, 167.8 | | 120.6 | 0.72 to 0.75 |
| Host experts, no drafts | 125.8 | 125.7 | 77.9 | 0.62 |
| Host experts, MTP, 3 drafts, `--expert-dma-share 0.5` | 170.1 | | 123.5 | 0.73 |

Each drafted answer is the answer without drafts at the same pass count, the host experts' and the
CPU share's the device experts', and the overlay's at `T = 1` the base model's, byte for byte. A
token runs 72 visits at `T = 3` against 40 (0.56). MTP accepted 61.2% of its two drafts for the
base and 70.7% at `T = 3` (51.3% and 59.2% of three with host experts), DFlash2 47.4% and 63.2%
(2.90 and 3.53 tokens a round). A first pass of the device runs, started right after the engine
checks, measured 135.3 (`T = 1`), 87.8 (`T = 3`), 171.4 and 140.7 tok/s (MTP); the cause was not
found, and the two later passes in the table repeat each other. Speed over two devices was not
measured: the second card's link is PCIe 3.0 x4.

**Context lookup.** The MTP rows predate the [context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup)
that a request without `--spec` now adds beside the MTP block; `--spec mtp` drafts as they did. On
that section's card (another RTX 3090 at 350 W, its default limit; EPYC 7502) and copy prompt (400
tokens that repeat a 1,959-token prompt word for word; `ninfer-serve`, a context of 16,384, the
table in RAM, greedy, thinking off), one run each at `T = 3`, decode tok/s:

| Experts | No drafts | Without `--spec` (MTP, lookup 8, 7 drafts) | Drafts accepted | CUDA Graphs, MiB |
|---|---:|---:|---:|---:|
| Device | 92.7 | 288.7 | 343 of 353 | 14 and 168 |
| Host | 83.0 | 259.3 | 343 of 358 | 22 and 238 |

The four answers are one text; the lookup proposed 339 of the drafts and 334 of them were
accepted. Against the base model's runs there (163.3 tok/s without drafts and 497.2 without
`--spec` on device experts, 452.7-453.3 on host experts) three passes decode the copy at 0.57 of
its speed without drafts and at 0.57 to 0.58 with them. With device experts `nvidia-smi` showed
23,386 and 23,350 MiB in use of the card's 24,576 at this context.

**Memory** at a context of 4,096, one request, BF16 KV: with device experts and no drafts the
sequence state grows from 147 to 264 MiB (its keys and values from 80 to 144 MiB), the workspace
from 1,681 to 2,011 MiB and the CUDA Graphs from 10 to 20 MiB, and the planned device total from
20.3 to 20.8 GiB of the card's 24; the overlay's weights take 0.05 GiB. With host experts and MTP
the state grows from 155 to 272 MiB, the workspace from 2,153 to 2,486 MiB and the CUDA Graphs
from 82 to 152 MiB, and the expert cache gives up 50 MiB (17,227 to 17,177 MiB).

Not run with the adapter: answer quality (AIME and the like), speed over two devices, images and
video, a context lookup past that one prompt, rounds of more than a few requests, the UD-IQ1_S,
UD-Q4_K_M and Q8_0 artifacts, and cards other than the RTX 3090 (`sm_86`).
