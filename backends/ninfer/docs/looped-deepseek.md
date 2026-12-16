# Looped DeepSeek

Run repeated core blocks on DeepSeek-V4.1.

[Return to Looped Qwen3.8 and loop adapters](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)

## Looped DeepSeek-V4.1

Jason Titus's [Looped DeepSeek-V4.1-Flash](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)
([sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash),
revision `fd4a6945`, MIT) runs blocks 24-35 of DeepSeek-V4.1-Flash-1017's 40 again a token. The
adapter (35,405,824 FP32 parameters) comes as kforge's sushi export (`sushi-dsv41-loop-v1`): the
repository's root holds checkpoint `r5a-000300`, which the release runs on full-precision weights
with two passes and no LoopCD; `checkpoints/` adds `r5a-000250`, which it runs on Sushi's 1.75-bit
STQ pack with two passes and LoopCD 0.3, and `r5a-000225` and `r4bp-000200`. NInfer runs such an
adapter as the `loop` component of a [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html) artifact. The transcription
follows the release's vLLM plugin (`vllm_loop/dsv41_loop`: `plugin.py` and `math_ops.py`) and
Sushi's looped decoder ([beamivalice/sushi#280](https://github.com/beamivalice/sushi/pull/280)).

### The DeepSeek-V4.1 adapter's mathematics

DeepSeek-V4.1 carries four hyper-connection streams of 5,120, and each sublayer collapses them
with the pre mix of the sublayer before it ([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#what-runs)). With `T`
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

[WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all)
holds two checkpoints as overlays, every tensor FP32 as published (141,725,696 bytes, 0.13 GiB
each):

| File | Checkpoint | Defaults |
|---|---|---|
| `Looped-DeepSeek-V4.1-Flash-r5a-000300-adapter-ninfer-v3.ninfer` | the repository's root, `r5a-000300` | two passes, no LoopCD |
| `Looped-DeepSeek-V4.1-Flash-r5a-000250-adapter-ninfer-v3.ninfer` | `checkpoints/r5a-000250` | two passes, LoopCD 0.3 against the previous pass |

`--loop-adapter` attaches either to the published IQ1_M and Coder IQ2_XXS artifacts
([DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#running)); the overlays change no routed expert, so the Coder's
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

The options are those of [running](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running). The overlay's LoopCD weight applies from two passes
on (`--loop-cd-omega auto`), as the release runs its 1.75-bit recipe; a request with thinking off
runs without LoopCD, as Sushi's does:

```bash
M=WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-all
A=WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-all
hf download WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-all \
  DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --local-dir models
ninfer $M --ngram-table models/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer --expert-residency host \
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
card; the base model's rates with every expert pinned are in [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#measurements).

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
