# Perplexity evaluation

`ninfer-perplexity` measures the causal perplexity produced by a v3 `.ninfer` artifact.
It uses the artifact's tokenizer, Text model, selected Main KV representation, final normalization,
and main output head. It is an offline evaluator, not a serving endpoint or a logits-export API.
Only Text weights and resources are loaded; Vision and speculative components are not required.

For a worked example, see the [Qwen4 n-gram table comparison](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).
It changes the table format with the model weights, KV format and evaluation windows held fixed.

## Run the fixed corpus

The repository includes `ninfer-ppl-1m-v1`, a fixed set of 16 independent UTF-8 streams covering
English reference text, English long-form text, Chinese reference text, and NInfer C++/CUDA code.
`full` selects all streams; `--quick` selects one stream from each domain.

```bash
./build/apps/ninfer-perplexity models/qwen3_8_27b.ninfer \
  --corpus eval/corpora/perplexity-1m/manifest.json \
  --quick \
  --kv-dtype int8
```

A [launch configuration file](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files) can hold the options and the
artifact (`--config FILE`); the command line overrides it.

The default evaluation uses a 4,096-token context and a 2,048-token stride. Use `--context` and
`--stride` to change that protocol, or score one UTF-8 file with `--text FILE`. The available Main
KV representations are the server's: `bf16`, `int8`, `fp8`, `rk8v4`, `rk4v4`, `rk4v4-e8`,
`rk2v4-e8`, `nvfp4`, `k8v4`, the [sealed](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) `sk4v4`, `sk4v2` and `sk2v2`, and `bf16p`, which scores as
`bf16` does. Inkling 2 scores its MXFP8
default without `--kv-dtype` (`mxfp8`) and quantizes the same eight full-attention visits under
`int8`, `rk8v4`, `rk4v4`, `fp8`, `nvfp4`, `k8v4`, `rk4v4-e8`, `rk2v4-e8` or a sealed format; the windowed rings stay F16 ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#kv-cache)). Its
`--loop-kv last-full` or `last-all` scores the [shared loop KV](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#shared-loop-kv) in calls of
up to 256 tokens; `report.json` records the mode as `loop_kv`. A model with a
[loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running), its own or an overlay that `--loop-adapter` attaches, scores the
adapter's passes, LoopCD and halting head unless `--loop-passes`, `--loop-cd-omega`, `--loop-cd-ref`
or `--loop-halt-threshold` say otherwise, as Inkling 2 scores [LoopCD-Hidden](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-hidden) with `--loop-cd-omega` and
[LoopCD-Logits](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#loopcd-logits) with `--loop-cd-mode logits` or `adaptive` beside it;
`report.json` records them as `loop_adapter`, `loop_passes`, `loop_cd_mode`, `loop_cd_omega`,
`loop_cd_ref` and `loop_halt_threshold`. Flint
and Muse Glimmer score their F16 caches without `--kv-dtype` (or with `bf16`) and quantize their
14 and 13 full-attention blocks under `int8`, `rk8v4`, `rk4v4`, `fp8`, `mxfp8`, `nvfp4`, `k8v4`,
`rk4v4-e8`, `rk2v4-e8` or a sealed format ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache), [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache)); DeepSeek-V4.1 keeps BF16 and
scores it without `--kv-dtype` or with `--kv-dtype bf16`. DeepSeek-V4.1 reads every window from
`<｜begin▁of▁sentence｜>`, which it puts in front of a window that lacks it; the scored tokens stay
the window's own.

Seven of them were measured on this corpus with Qwen3.8-27B on an RTX 3090; the results, alongside
each format's size and decode speed, are in [`docs/config-calculator.html`](https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html).
`--fast-prefill-kernel` scores an `int8` or `rk*` cache with the fast prompt-attention kernel and
an `fp8` cache with its in-register dequant kernel (as
`ninfer-serve --fast-prefill-kernel` prefills); `report.json` records it as `fast_prefill_kernel`.
`--fast-prefill` scores through the lossy prompt routes it turns on (Mistral 5's integer
products, Muse Glimmer's int8 tensor cores on Ada cards); `report.json` records it as `fast_prefill`.
`--gguf-shared-scales` scores a GGUF's products with one activation scale per 128 values;
`report.json` records it as `gguf_shared_scales`. `--int4-w4a8` scores packed INT4 weights with INT8 activations (`int4_w4a8`).
Use the [experimental MoE routing options](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing) to compare expert
counts on the same corpus. The report's `prefill_signature` and default output path include
the override, for example `-k16` or `-k16-token-alpha`.

The evaluator also takes the server's `--devices` (one pipeline stage per GPU, or with
`--tensor-parallel`, `--tensor-split`, `--expert-placement`, `--tensor-attention`,
`--tensor-parallel-transport` and `--tensor-parallel-prompt-partials` a share of every layer per
GPU),
`--invariant-attention`, its
MoE residency options (`--expert-residency`, `--expert-cache-mib`) for native Qwen, Gemma 4, Flint,
DeepSeek-V4.1, Inkling 2 and Qwen3.8-Flash-Next, `--expert-route-bias` (which here biases every
scored chunk, where the CLI and server bias only decode and verification calls:
[route bias](https://iamwavecut.github.io/ninfer-all/docs/options.html#route-bias-toward-held-experts)), its Qwen3.8-Flash-Next n-gram options (`--ngram-table`,
`--ngram-residency`, `--ngram-io`, `--ngram-io-depth`, `--ngram-hot-profile`, `--ngram-ram-mib`,
`--ngram-lock`, `--ngram-dedupe`, `--no-ngram-table`; DeepSeek-V4.1's Engram table takes them
too), `--kv-resident` (streamed sparse-attention KV), the [Qwen4 and Flash-Next
pooled key format](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys) (`--qsa-indexer-dtype`), and its
precision options (`--prefill-cublas`, `--lm-head-q4/q6`, `--embedding-q4/q6`, `--gdn-state-fp16`,
`--mlp-a8-decode`, `--no-prefill-a8`, `--ada-fp8`, `--iq1m-experts`), and the
[adapter and control vector options](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors) of a Qwen3.5-core
model (`--lora`, `--lora-scaled`, `--lora-init-without-apply`, `--control-vector`,
`--control-vector-scaled`, `--control-vector-layer-range`), scoring with every adapter at its startup
scale.

```bash
./build/apps/ninfer-perplexity models/qwen3_8_27b.ninfer \
  --text notes.txt \
  --context 16384 --stride 8192 \
  --kv-dtype int8
```

A window runs in calls of up to 512 tokens (256 for Gemma 4, Flint, Hy4-Flash, Inkling 2,
DeepSeek-V4.1 and Muse Glimmer), the rows one call of the output head takes. Where the model runs its prompts in
[spans](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution), a window does too: each layer takes a span's calls
one after another, so its experts in host memory or on disk cross the bus once a span, and the calls'
widths, and with them the results, stay the same.

Run `./build/apps/ninfer-perplexity --help` for the complete command surface. The evaluator loads
the model once, reads and tokenizes every selected stream before scoring, and writes readable
startup, corpus, scoring, and per-stream summaries to stderr. Interactive weight loading and
scoring use one transient progress line; redirected scoring emits persistent progress every ten
seconds. `--log-level debug` exposes internal startup and stream-begin detail. The final
domain/overall table remains product output on stdout; the independent full-precision machine
report is `report.json` under `profiles/perplexity/` unless `--output` supplies an empty directory.

For KV-format comparisons, the recommended long-context profile is the full corpus with
`--context 65536 --stride 32768` and without `--quick`.

## Held-out corpus

`ninfer-ppl-1m-v1` is built from public datasets the model has almost certainly trained on, which
can understate the cost of a weight or KV representation change. The repository also includes
`ninfer-ppl-heldout-2026-09-v1`: 12 streams written after Qwen3.8's release, covering new English
and Chinese Wikipedia articles, arXiv abstracts, new GitHub code in four languages, recent code of
the fork it was built in, and chat-template conversations. Use it to judge representation quality,
and keep `ninfer-ppl-1m-v1` for comparisons with numbers already published against it. Its
selection rules and limitations are in its
[README](https://iamwavecut.github.io/ninfer-all/eval/corpora/perplexity-heldout-2026-09/).

```bash
./build/apps/ninfer-perplexity models/qwen3_8_27b.ninfer \
  --corpus eval/corpora/perplexity-heldout-2026-09/manifest.json \
  --quick \
  --kv-dtype int8
```

Perplexity alone compares two artifacts only through the reference text. `tools/eval/gguf_eval.py`
measures a weight encoding's KL divergence from a reference model on the same streams with
llama.cpp's `llama-perplexity`. Every grouped NInfer format maps exactly onto llama.cpp Q8_0
blocks (a 64-weight group is two blocks sharing its FP16 scale), so `export` writes any recipe's
encoding of the BF16 checkpoint, including role/format plans the engine cannot run yet, into a
copy of a Q8_0 template GGUF whose weights dequantize to exactly the engine's values. `reference`
saves the reference logits (`--kl-divergence-base`) of each stream's first chunks, `score` reports
PPL, mean and 99th-percentile KLD and top-token agreement per stream, `probe` measures the KLD that
one band of layers adds at a lower format, and `table` summarizes the scored variants:

```bash
python3 tools/eval/gguf_eval.py reference --model ref-q8_0.gguf --base-dir kld-base \
  --corpus eval/corpora/perplexity-heldout-2026-09 --llama-perplexity <llama-perplexity>
python3 tools/eval/gguf_eval.py export --source /path/to/Qwen3.8-27B --template q8_0.gguf \
  --encoder search-neg --imatrix imatrix.gguf --plan 'mlp/down=q4' --device cuda --out search.gguf
python3 tools/eval/gguf_eval.py score --model search.gguf --name search --base-dir kld-base \
  --out kld-results --llama-perplexity <llama-perplexity>
```

The template must be a Qwen3.8-27B Q8_0 GGUF with llama.cpp's tensor names and Q8_0 layout (the
GDN `a`/`b` projections and the MTP layer keep its values). `--encoder` is `rtn`
(`grouped_absmax`), `search` or `search-neg` (`grouped_search` without or with signed scales).

`--disjoint` replaces the sliding windows with back-to-back windows of `--context` tokens, each
scored from its second token on, and drops a partial window at the end. That is the protocol of
the WikiText-2 perplexities quantization papers and model cards quote (GPTQ lineage: the test rows
joined by blank lines, 2,048-token windows). With the test split written to a file:

```bash
./build/apps/ninfer-perplexity models/qwen3_8_27b_gsq_rco_iq3_s.ninfer \
  --text wiki.test.joined.txt --context 2048 --disjoint --kv-dtype bf16
```

Past the model's native window `--rope-yarn` applies YaRN at factor `--context` / native, and
`--rope-yarn-factor F` at a fixed factor in `[1,4]` whatever the window is (default `1`, native
RoPE), for every family (the Qwen3.5 text and MTP layers, Qwen3.8-Flash-Next's sparse attention
with its indexer, Gemma 4's full-attention blocks). `--rope-scaling-factor F` instead interpolates
positions past `--rope-scaling-original-context` (default: the native window) linearly by `F` in
`[1,32]`, keeping the angles of every position up to it; the Qwen3.5 family takes it, the others
refuse it. None changes the artifact or the default 4,096-token window; long-context extrapolation
is not a quality guarantee, so keep the factor fixed while comparing other numerical settings. The
report records all four settings. A window past the native positions is the way to measure the
extension: one `--disjoint` window of `--context` tokens, with `--rope-yarn` and without, against
the native window on the same text ([measured](#past-the-native-window)).

## Past the native window

`scripts/pods/rope_perplexity.py` joins the fixed corpus's sixteen streams in manifest order into
one text of about a million tokens and scores it in one `--disjoint` window of 524,288 tokens, twice
the native 262,144 positions, with plain RoPE and with `--rope-yarn` (factor 2), and in windows of
the native width. The reference column scores the same tokens as the long window, in native
windows. On an NVIDIA A40 (CUDA 12.8, sm_86 build) with the default KV format (`int8`),
Flash-Next with `--expert-residency host`:

| Model | Scored tokens | Native windows | Plain RoPE | `--rope-yarn` | Tokens/s, plain / YaRN |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B IQ3_S | 524,287 | 6.5626 | 6.5750 (+0.2%) | 6.5724 (+0.1%) | 592 / 593 |
| Qwen3.8-Flash-Next IQ3_S | 524,287 | 5.2979 | 5.3079 (+0.2%) | 5.3325 (+0.7%) | 183 / 223 |
| Gemma 4 26B-A4B QAT Q4_0 | 1,048,574 | 270.51 | 296.72 (+9.7%) | 230.79 (−14.7%) | 744 / 777 |

Flash-Next's rates predate two changes to its host experts: perplexity, which loads no MTP block,
now fills the expert cache from the routing profile's text layers, and a prompt chunk's slot pool
puts uncached experts into free cache slots. On an RTX A6000 (Q2_0 release, 4,096-token windows
advancing by 2,048 over the first 40 KB of the WikiText sample, `int8` KV) the two raised host
experts from 84-85 to 919-927 tokens per second (device experts: 949), the pool's admission alone to
656-661.

Only whole windows are scored: the Qwen tokenizer makes the text 1.04 million tokens, one long
window, and Gemma's 1.09 million, two. A long window gives its later tokens up to twice the
context, which can lower perplexity by itself, so the plain and YaRN columns, at the same window,
isolate the rotation:

- Qwen3.8-27B scores within 0.04% of itself with YaRN and without, and within 0.2% of the native
  windows: on this text twice its window neither helps nor hurts.
- Qwen3.8-Flash-Next scores 0.5% higher with YaRN than with plain RoPE (5.3325 against 5.3079),
  and within 0.2% of the native windows without it. Its plain and YaRN runs ran on two different
  2×A40 pods; YaRN changes only the rotation table, so the speeds compare the hosts.
- Gemma 4 scores 22% lower with YaRN than with plain RoPE, in both long windows (1,216 against
  1,498 on the English prose, 43.8 against 58.8 on the Chinese and code). This checkpoint's
  perplexity on raw prose is high at any window (1,093 on the WikiText stream and 338 on the PG-19
  stream in 8,192-token windows; about 20 on the NInfer code stream), so the comparison holds for
  this text, not as a quality level; Google publishes no extension of the window, and no task past
  it was measured.

## Metric

For a stream `x[0..N)`, every token after `x[0]` is scored exactly once. A window `[b,e)` with target
suffix `[s,e)` contributes:

```text
log p(x[i] | x[b], ..., x[i-1])  for i in [s,e)
```

Each window starts from empty State and Main KV, so history before `b` is deliberately excluded.
The reported metric is therefore fixed-window, truncated-context causal perplexity:

```text
mean_nll = -sum(logprob) / scored_tokens
perplexity = exp(mean_nll)
```

The first window scores `[1,min(context,N))`. Each later window advances by `stride` targets while
retaining up to `context-stride` preceding tokens as local context. Streams never share history.

## Comparing runs

For a numerical comparison, keep the corpus, context, stride, and execution settings fixed except
the variable being measured. Compare KV formats with the same artifact and weight formats with the
same KV format.

The corpus name is a workload scale, not an exact token count. Exact input and scored-token counts
are runtime results from the current artifact tokenizer and are recorded in each report. Reports
contain unrounded NLL/PPL values for every window, stream, domain, and the token-weighted overall
aggregate.

The schema-v4 report identifies the artifact's architecture, public name, actual weight formats
and prefill signature alongside the workload and numerical results; its execution configuration
records `rope_yarn`, `rope_yarn_factor`, `rope_scaling_factor` and `rope_scaling_original_context`.
