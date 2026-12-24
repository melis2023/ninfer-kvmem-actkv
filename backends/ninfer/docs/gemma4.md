# Gemma 4 26B-A4B and 31B

NInfer runs two of Google's Gemma 4 models (`Gemma4ForConditionalGeneration`: the text model
`Gemma4ForCausalLM` and its vision tower) from the official quantization-aware-trained GGUF
releases: the MoE 26B-A4B,
[`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf),
and the dense 31B,
[`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)
([below](#gemma-4-31b)). This guide describes the 26B-A4B; the 31B runs the same way except where
its section says otherwise. It is its own model family next to Qwen3.5 and Flash-Next: its own executor
(`src/models/gemma4`) and Engine core (`src/runtime/engine/gemma4_core`), sharing the Qwen3.5
frontend for tokenization, chat templates, output parsing and the serving protocols.

| Reference | Use this page to |
|---|---|
| [Gemma 4 validation](https://iamwavecut.github.io/ninfer-all/docs/gemma-results.html) | Check the measurement setup and numerical tests. |

## What runs

- **The model.** 30 blocks of hidden width 2816: five sliding-window blocks (window 1024, head
  width 256, 16 query and 8 key/value heads) to every full-attention block (head width 512, 16 query
  heads over 2 key/value heads, keys used as values, proportional RoPE over a quarter of the
  width). Each block runs a dense GeGLU MLP (2112) beside 128 routed experts (8 per token, width
  704), with Gemma's sandwich norms and per-layer output scale, a tied 262,144-token head and the
  final logit soft cap.
- **The weights stay the release's blocks.** Every matrix is the GGUF's Q4_0 (the tied token table
  Q6_K), imported row for row without requantization (13.4 GiB) and multiplied by the GGUF kernels:
  vector kernels for up to eight tokens and, for host or disk experts the device cache does not hold
  entirely, for decode and verification calls of 9 to 64 while the CPU computes a share of the
  misses (the default), otherwise where they are no slower ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)),
  integer matrix kernels for prompt chunks and other wider calls, the
  expert products over the routed experts only. A mixed-format GGUF of the same model (a Q4_K_M
  quantization with Q6_K values, Q6_K MLP up projections beside Q4_K gates, Q5_0 or Q8_0 expert
  down projections; Q5_1 down projections in Unsloth's UD-Q4_K_M; BF16 experts in its UD-Q8_K_XL)
  converts and runs the same way, each matrix in its own format: an MLP's gate and up are one
  parent under the fused kernel where their formats match, and two products where they differ.
- **The full-attention cache holds values only.** Those blocks' keys are their values times the
  key norm's gamma, rotated: the cache keeps V (10 KiB per token for the five blocks) and the
  attention derives each key from it as it reads it, with the same rotations the keys were stored
  with.
- **Every row-coded KV-cache format of the engine.** `--kv-dtype` keeps the caches in F16 (`bf16`, the
  default, or `fp16`) or in int8, fp8, rk8v4, nvfp4, k8v4, rk4v4, rk4v4-e8 or rk2v4-e8, the engine's own
  codecs; see [below](#kv-cache-formats). `bf16p` packs BF16 rows, so Gemma, whose plain cache
  is F16, refuses it. The [sealed formats](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) are refused
  as well.
- **Speculative decoding with the release's assistant.** The multi-token-prediction drafter Google
  publishes beside the model (`Gemma4AssistantForCausalLM`, four blocks of width 1024 that read the
  target's own KV cache) drafts up to seven tokens a round (`--spec mtp --draft-tokens N`); the
  target verifies them in one pass and every token it keeps is its own sample, so the output is
  what plain decoding produces. See [below](#speculative-decoding-with-the-assistant). With
  `--gumbel-sampling` a sampled request drafts the assistant's own draws
  ([coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)). The 31B also drafts with z-lab-layout DFlash and
  DSpark drafters converted into its artifact (`--spec dflash`, `--spec dspark`, DSpark's under
  the same noise with `--gumbel-sampling`; see [below](#dflash-and-dspark-drafters-for-the-31b)).
- **Images and video.** The release's vision tower (27 blocks of width 1152) turns each picture or
  video frame into soft tokens in the prompt, on the GPU, streamed from pinned host memory, or on
  CPU threads (`--vision-residency`); see [below](#images-and-video).
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2048
  tokens (1024 or 512 on a card without room for them, [below](#memory-and-context)), prefix
  reuse across turns and requests with host-memory images ([below](#prefix-reuse)), structured
  output, tool calls in Gemma's
  `<|tool_call>call:NAME{...}<tool_call|>` form returned as OpenAI tool calls (a forced
  `tool_choice` ends the generation prompt with Gemma's own opener, `<|tool_call>call:NAME{`, so
  the model continues with the arguments; see [forced selection](https://iamwavecut.github.io/ninfer-all/docs/responses.html#function-tools); a
  call the model opens before it closes its thought ends the thought and is returned as a call),
  streaming, reasoning in its own channel when thinking is on, and causal scoring
  (`ninfer-perplexity`).
- **Tool history.** An assistant message with both text and `tool_calls` renders its text before
  the calls, the order the model writes them in, and the model turn stays open after the tool
  response. The release's template alone writes that text after the response and closes the turn,
  so the next generation starts without a `<|turn>model` header and the answer opens with a stray
  `thought` line. NInfer gives the template such a message as two messages of one turn; the
  template itself is the release's. With `preserve_thinking`, a message with reasoning that a later
  user message follows is left whole. Argument keys the model wraps in plain quotes lose them.
- **Dependent launches.** On sm_90 and newer cards the decode graph launches each kernel as a
  programmatic dependent of the one before it
  ([programmatic dependent launch](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html#programmatic-dependent-launch)).
  Greedy decode with MTP drafts on an RTX 5090 went from 371.1 to 382.7 tok/s with the same tokens.
- **Dense MLP beside the routed experts.** A decode or verification call of up to 8 rows with
  device experts runs the block's dense MLP on a second stream of its graph, beside the router and
  the routed experts, and joins it before the FFN combine. Greedy decode of the 26B without drafts
  went from 388.4 to 436.5 tok/s on an RTX 5090 and from 207.5 to 221.7 on an RTX 3090, with the
  same tokens. With host or disk experts the dense MLP runs while the missing experts arrive
  ([expert residency](#expert-residency)).
- **Expert read-ahead.** With the experts on the GPU, a decode call of one row guesses each MoE
  block's experts from the block before: its FFN combine also writes its output normalized for the
  next block's router, which scores it on a side stream, and the next block reads its five likeliest
  experts' rows into L2 while its attention runs. A card reads at most as many experts as a quarter
  of its L2 holds, none below two, so an RTX 3090's 6 MiB reads none. The reads change no value.
  Greedy decode of the 26B without drafts went from 424.1-424.5 to 437.4-437.5 tok/s on an RTX 5090
  with the same tokens; reading 3, 4, 6, 7 or 8 experts ran 432.3, 434.2, 434.9, 432.4 and 430.4
  tok/s against 436.9 for five.
- **Weight read-ahead.** With the experts on one GPU, a narrow decode or verification call also
  reads each block's weights into L2 ahead of the kernels that take them, on two lanes beside the
  call's stream ([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): at a block's start its
  output projection, dense MLP and router, then the next block's QKV rows, as far as the L2 cache
  holds them. A Blackwell card launches in calls of up to eight rows and an earlier card in calls
  of one or two (wider calls lost 3-4% at 4 and 8 requests on an RTX 4090); a card whose L2 cache
  is under 16 MiB, an RTX 3090 among them, launches none. The reads change no value. Greedy
  decode of the 26B, the two turns of a chat, the same tokens in every pair (2026-12-07, each card
  at its default power limit):

  | Card | Drafts | Before | Now |
  |---|---|---:|---:|
  | RTX 5090 | none | 448.9 / 439.6 | 468.7 / 461.2 |
  |  | `--spec mtp --draft-tokens 3` | 740.6 / 699.5 | 769.8 / 721.5 |
  | RTX 4090 | none | 276.3 / 270.8 | 303.8 / 295.8 |
  |  | `--spec mtp --draft-tokens 3` | 521.5 / 534.0 | 521.2 / 533.5 |

  1, 2, 4 and 8 requests without drafts ran 449.1, 664.5, 941.5 and 1,279.7 tok/s before and
  468.5, 703.0, 966.5 and 1,282.3 now on the RTX 5090, and 275.6, 437.8, 626.8 and 827.1 before
  and 302.4, 466.8, 626.6 and 827.0 now on the RTX 4090. One request gained in every KV format:
  on the RTX 5090 from 4.3% (`fp16`, 449.6 to 468.8 tok/s) to 6.4% (`rk2v4-e8`, 413.2 to 439.6),
  on the RTX 4090 from 4.1% (`nvfp4`, 256.8 to 267.3) to 11.1% (`fp8`, 275.5 to 306.1). The dense
  31B on the RTX 5090 decoded as before: 83.4 / 82.0 and 83.4 / 81.8 tok/s without drafts, 252.8 /
  245.0 and 253.5 / 245.5 with `--spec mtp --draft-tokens 3`.
- **Router clears the expert sums.** The decode call's router kernel also zeroes the block's
  fixed-point expert sums, so the graph has no memset node per MoE block. Greedy decode of the 26B
  without drafts on an RTX 5090 went from 437.6 to 439.0-439.2 tok/s with the same tokens.
- **Prompt chunks without logits.** A chunk before the prompt's last, or before a scoring call's
  first scored position, runs its last block only up to the key/value store: that block's attention
  output, MLP and experts feed only the head. The stored rows are those of the whole block, so
  caches and logits keep their bits.
- **Thinking.** Off unless asked for, as the release's chat template has it: a request turns it on
  with `chat_template_kwargs: {"enable_thinking": true}`, and the reasoning arrives as
  `reasoning_content`. A thinking budget (`--thinking-budget`, `--default-thinking-budget`, a
  request's) counts the tokens of the thought channel the model opens; once reached, the engine
  closes the channel with Qwen's early-close guidance and `<channel|>`, masks `<|channel>` for the
  rest of the response, and the model answers. `--reasoning-loop conclude` closes it the same way
  ([Serving](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)).
- **Sampling defaults.** The release's `generation_config.json`: temperature 1.0, top-k 64, top-p
  0.95.

Not built for this family: DFlash and ngram copy drafts, pipeline stages over several GPUs, and of
the context cache the shared paged KV pool. Several GPUs divide
the routed experts of the MoE model instead (`--devices 0,1 --tensor-parallel`, experts on the
devices; [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)).

Prompt chunks stage the matrix kernel's tiles through `cp.async` (`gguf_matrix/<format>` and
`gguf_moe_matrix/<format>`, [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)) at every
column tile, 16 to 128 columns, for the QAT release's Q4_0 projections and experts, and for the
Q4_K, Q5_0, Q5_K and Q8_0 matrices of a mixed-format GGUF such as HauhauCS's, where the card's
profile takes them. The 26B's 704-wide expert rows and the 2,112-wide rows of its dense MLP start
on 4 bytes only; staged, they copy 4 bytes at a time. Experts need 16-byte aligned expert pointers
(`MoeTable::aligned16`): device banks, and the delivery's banks and slots that bring host or disk
experts to the device. The values are those of the synchronous loop. On an RTX 3090 (350 W) a
3,655-token prompt of the QAT release prefills at 7.61-7.62k instead of 6.43-6.51k tokens/s with
the synchronous loop, and a 296-token prompt at 3.35k instead of 3.19k, with the same perplexity.

## Converting

The converter reads the weights from the GGUF and the tokenizer, chat template and generation
config from the Hugging Face release:

```bash
mkdir -p models/gemma4/hf
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json \
         processor_config.json; do
  curl -fsSL -o models/gemma4/hf/$f https://huggingface.co/google/gemma-4-26B-A4B-it/resolve/main/$f
done
hf download google/gemma-4-26B-A4B-it-qat-q4_0-gguf gemma-4-26B_q4_0-it.gguf --local-dir models/gemma4

python -m tools.convert --model models/gemma4/hf --recipe gemma4_gguf \
  --source gguf=models/gemma4/gemma-4-26B_q4_0-it.gguf --name Gemma-4-26B-A4B-it-QAT \
  --out models/gemma-4-26B-A4B-it-qat-q4_0.ninfer --device cpu
```

The conversion takes under three minutes and writes one 14.5 GB `.ninfer` file.

The stored `tokenizer.json` carries Google's glitch-token remediation. The Gemma 4 releases share
one tokenizer, and Google patched it in E2B, E4B and 12B
([E2B-it #51](https://huggingface.co/google/gemma-4-E2B-it/discussions/51),
[E4B-it #50](https://huggingface.co/google/gemma-4-E4B-it/discussions/50),
[12B-it #55](https://huggingface.co/google/gemma-4-12B-it/discussions/55)) but not in 26B-A4B or
31B: tokens whose embeddings collapsed to nearly one vector (`CYCLONEDB`, `drawingCodehint`) lose
the BPE merges that build them, so their text encodes as trained subwords, and the one
single-character token among them, `U+2127A`, becomes `<glitch_pruned_249788>`, so the character falls
back to its UTF-8 bytes. The converter applies the union of the three patches
([`gemma4_glitch_tokens.json`](../tools/convert/gemma4_glitch_tokens.json): 298 merges of 260
tokens and the one renamed token); applying one patch's list alone reproduces Google's file for that
model byte for byte. In the 26B-A4B and 31B QAT token tables these 261 tokens sit in the same
cluster: their cosine to its centroid is 0.869 to 0.999 (median 0.981 and 0.998), against a median of
0.155 and 0.076 for random tokens. Token ids and the vocabulary stay; 257 of the 261 strings now
encode differently (the other 4 were already encoded through other tokens), and 2.27 million tokens
of WikiText, C++ and Markdown encode exactly as before. The artifact's provenance records the edit
(`resource_edits`).

The assistant joins as the artifact's `mtp` component from a llama.cpp `gemma4-assistant` GGUF.
The QAT model takes the QAT assistant (Google's model card: a QAT target needs a QAT drafter);
Unsloth publishes it quantized to Q4_0, the format its training targets, and the converter imports
its blocks as they are (252 MB):

```bash
hf download unsloth/gemma-4-26B-A4B-it-qat-GGUF mtp-gemma-4-26B-A4B-it.gguf --local-dir models/gemma4
python -m tools.convert --model models/gemma4/hf --recipe gemma4_gguf --components text,mtp \
  --source gguf=models/gemma4/gemma-4-26B_q4_0-it.gguf \
  --source mtp=models/gemma4/mtp-gemma-4-26B-A4B-it.gguf --name Gemma-4-26B-A4B-it-QAT \
  --out models/gemma-4-26B-A4B-it-qat-q4_0-mtp.ninfer --device cpu
```

An artifact with the assistant runs without it too unless `--spec mtp` asks for it.

The vision tower joins as the `vision` component from the release's llama.cpp `mmproj` GGUF
(projector `gemma4v`): its BF16 matrices and FP32 norms as stored, the patch projection and the
position table stored as BF16 (their F32 values are BF16 values, which the converter checks), and
the release's `processor_config.json` for the image and video budgets (1.07 GiB more):

```bash
hf download google/gemma-4-26B-A4B-it-qat-q4_0-gguf gemma-4-26B-it-mmproj.gguf --local-dir models/gemma4
python -m tools.convert --model models/gemma4/hf --recipe gemma4_gguf --components text,mtp,vision \
  --source gguf=models/gemma4/gemma-4-26B_q4_0-it.gguf \
  --source mtp=models/gemma4/mtp-gemma-4-26B-A4B-it.gguf \
  --source vision=models/gemma4/gemma-4-26B-it-mmproj.gguf --name Gemma-4-26B-A4B-it-QAT-Q4_0-MTP \
  --out models/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer --device cpu
```

This conversion (14.75 GiB) is published as
[WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-all).

## Running

To change the number of routed experts per token on the 26B MoE model, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# A chat server for four concurrent requests over 40K-token contexts.
ninfer-serve models/gemma-4-26B-A4B-it-qat-q4_0.ninfer --model-id gemma4 \
  --max-context 40960 --max-concurrency 4

# One prompt from the CLI.
ninfer models/gemma-4-26B-A4B-it-qat-q4_0.ninfer --prompt "Explain RoPE in two sentences."

# With the assistant drafting two tokens a round.
ninfer-serve models/gemma-4-26B-A4B-it-qat-q4_0-mtp.ninfer --model-id gemma4 \
  --max-context 40960 --max-concurrency 4 --spec mtp --draft-tokens 2

# Images and video as well.
ninfer-serve models/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer --model-id gemma4 \
  --max-context 40960 --max-concurrency 4 --spec mtp --draft-tokens 2 --vision
```

Past the native 262,144 positions `--rope-yarn` (or a fixed `--rope-yarn-factor F`, `1..4`) rotates
the five full-attention blocks, the assistant's included, with YaRN at factor `--max-context` /
262,144, as it does for the Qwen families: their proportional RoPE schedule takes YaRN's
frequencies, and their queries the square of its attention factor; the sliding-window blocks never
see a distance past their 1024 positions and keep their rotation. Google publishes no extension of
this model's window, so this is the same mathematics without the vendor's measurement behind it:
the flag is accepted, the startup diagnostic and the `server_start` record's `engine.rope` say it
is on, and a perplexity past the window is the way to judge it on your text
([perplexity](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html#past-the-native-window)). Linear position interpolation
(`--rope-scaling-factor`) is refused for this model.

On a 24 GB card the weights take 13.4 GiB (the assistant 0.25 GiB more) and the prompt-chunk
workspace about 1.1 GiB. Every sequence holds its whole context from the start: the rings of the 25
sliding blocks (their 1024-token windows; 1280 rows with `--spec mtp`, whose rounds write their
drafts past the window), as much again for the rings' checkpoint while the context cache is on (the
default; `--no-prefix-reuse` drops it), and the values of the five full-attention blocks for every
context token. In F16 the rings take 200 MiB (250 MiB with `--spec mtp`) and the values 10 KiB per
token; the other formats' sizes are [below](#memory-and-context). Shared by all sequences: a 24 MiB
staging ring for prompt chunks, the keys a chunk derives from the values (2 KiB per context token),
with a quantized cache the F16 values a chunk reads back (2 KiB per context token), and the rotation
table (0.5 KiB per context token). In F16 with `--spec mtp`, one sequence of 40,960 tokens takes
1.0 GiB, four of 16,384 tokens 2.6 GiB and eight of 16,384 tokens 5.2 GiB. A configuration that
does not fit is refused at startup with the numbers.

## KV-cache formats

`--kv-dtype` selects the caches' storage. The 16-bit default keeps F16 rows (the prompt kernels'
type), which `bf16` and `fp16` both select. Every other format of the engine stores its codes and
scales per 256-wide block in the engine's KV row codings (`ops/kv_cache/kv_row.h`, the same that
Inkling 2's and Flint's 128-wide planes use), each block's codes and scales in two planes:

| `--kv-dtype` | sliding blocks: keys | sliding blocks: values | full-attention plane |
|---|---|---|---|
| `bf16` | F16 | F16 | F16 |
| `int8` | rotated INT8, G64 | INT8, G64 | INT8, G64 |
| `fp8` | rotated E4M3, one scale per 256 | E4M3, one scale per 256 | E4M3, one scale per 256 |
| `rk8v4` | rotated INT8, G64 | INT4, G32 | INT8, G64 |
| `nvfp4` | rotated NVFP4, G16 | rotated NVFP4, G16 | NVFP4, G16 |
| `k8v4` | rotated E4M3, one scale per 256 | rotated NVFP4, G16 | E4M3, one scale per 256 |
| `rk4v4` | rotated Lloyd-Max 4-bit, G64 | INT4, G32 | INT4, G32 |
| `rk4v4-e8` | rotated E8-lattice INT4, G64 | INT4, G32 | INT4, G32 |
| `rk2v4-e8` | rotated E8 roots (2 bytes per 8), G64 | INT4, G32 | INT4, G32 |

Rotated rows hold the normalized Sylvester-Hadamard transform of each block, as the engine's
formats store keys (and NVFP4 values): a decode step turns its queries to meet them, and a turned
value plane's output turns back. The full-attention blocks keep one plane, their values, from which
each key is derived (RoPE(v * k_norm)); the rotation by position rules out a Hadamard-rotated plane,
so it takes an unrotated coding at least as fine as the format's keys, or the packed INT4 value coding
for the 4-bit and 2-bit key formats.

A decode step stores its rows into the planes and its attention decodes them as it loads each tile
into shared memory. A prompt chunk still runs the F16 tensor-core attention, each tile of query
rows over only the key blocks its rows see (a sliding block's window in the staging ring, a full
block's causal prefix): the window before it comes back from the sequence's ring, its own rows are stored and replaced by the values they
represent, and a full-attention block's values come back from the plane up to the chunk's end, so a
chunk attends to what its decode steps will read. Speculative verification, the assistant's drafts
and prefix checkpoints read and copy the same planes.

### Memory and context

Per sequence, by format: the sliding blocks' rings (twice that with the context cache's checkpoint)
and the full-attention values per context token. The shared buffers above come on top.
`ninfer-serve --kv-page-budget N` puts every sequence's full-attention values in one pool of N MiB
instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

| `--kv-dtype` | rings, plain | rings, `--spec mtp` | full-attention values per token |
|---|---:|---:|---:|
| `bf16` | 200.0 MiB | 250.0 MiB | 10,240 B |
| `int8` | 103.1 MiB | 128.9 MiB | 5,280 B |
| `fp8` | 100.8 MiB | 126.0 MiB | 5,160 B |
| `rk8v4` | 79.7 MiB | 99.6 MiB | 5,280 B |
| `k8v4` | 78.5 MiB | 98.1 MiB | 5,160 B |
| `nvfp4` | 56.2 MiB | 70.3 MiB | 2,880 B |
| `rk4v4`, `rk4v4-e8` | 54.7 MiB | 68.4 MiB | 2,880 B |
| `rk2v4-e8` | 42.2 MiB | 52.7 MiB | 2,880 B |

The longest `--max-context` that `ninfer-serve --max-concurrency 8` starts with on the 24 GB RTX
3090, HauhauCS artifact (its mixed-format weights leave 7.50 GiB free with the assistant, 7.72 GiB
without), context cache on, no vision tower; each leaves 0.35 to 0.46 GiB free after startup for
the CUDA graphs captured while serving:

| `--kv-dtype` | 8 sequences, `--spec mtp --draft-tokens 2` | 8 sequences, no drafts |
|---|---:|---:|
| `bf16` | 24,576 | 36,864 |
| `int8` | 82,944 | 96,256 |
| `fp8` | 84,992 | 98,304 |
| `rk8v4` | 92,160 | 103,424 |
| `k8v4` | 94,208 | 105,472 |
| `nvfp4` | 163,840 | 179,200 |
| `rk4v4`, `rk4v4-e8` | 164,864 | 180,224 |
| `rk2v4-e8` | 173,056 | 186,368 |

The startup check counts everything that grows with the context or the sequences (the caches, the
checkpoints, the prompt chunk's derived keys, F16 values and full-attention mask) and keeps 1.5 GiB
for the rest of the workspace and the CUDA graphs. A card without that room (a 16 GB one with the
assistant or the vision tower) prefills in 1,024- or 512-token chunks instead: the check then keeps
512 MiB, and the chunk's planned workspace with 320 MiB for the CUDA graphs beside it (256 MiB for
kernel loading when the graphs are off) must fit what the caches leave. With host or disk experts
the full-attention values grow with the sequences, and sequences whose whole contexts do not all fit
share the room there is ([Shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches)): eight of 262,144 positions start on an RTX 4090.

### Quality and speed

Perplexity of eight disjoint 8,192-token windows of the NInfer source stream (65,528 scored tokens,
`ninfer-perplexity --context 8192 --disjoint`), for Google's QAT conversion and for HauhauCS's
Balanced tune of it:

| `--kv-dtype` | Google QAT | HauhauCS Balanced |
|---|---:|---:|
| `bf16` | 21.061 | 19.592 |
| `int8` | 21.170 | 19.984 |
| `fp8` | 21.070 | 19.697 |
| `rk8v4` | 20.281 | 18.518 |
| `nvfp4` | 22.465 | 21.501 |
| `k8v4` | 24.096 | 21.735 |
| `rk4v4` | 20.419 | 18.758 |
| `rk4v4-e8` | 19.472 | 17.437 |
| `rk2v4-e8` | 21.937 | 20.875 |

The formats whose sliding values are INT4 score below F16 on both checkpoints, and the NVFP4 values
of `nvfp4` and `k8v4` above it. The kernels match their FP64 oracles (see
[Numerical checks](https://iamwavecut.github.io/ninfer-all/docs/gemma-results.html#numerical-checks)); why a coarser value cache lowers this perplexity is not
established, so take the 8-bit formats' agreement with F16 as the measure of their fidelity and
check a 4-bit format on the task it will serve.

llama.cpp (`c83f3058b`) on the same QAT GGUF moves too, and not monotonically:
`llama-perplexity -c 8192 --chunks 8 -fa on` over the same text (it scores the second half of
each window, so its values sit on another scale) gives 18.337 with an F16 cache, 18.780 with q4_0
values, 18.298 with q8_0 values, 18.243 with q8_0 keys and values, 18.851 with q8_0 keys and q4_0
values, and 18.243 with q4_0 keys and values.

Decode tok/s of 128 tokens on a rented RTX 3090 held at 300 W (so below the 350 W numbers in
[Measurements](https://iamwavecut.github.io/ninfer-all/docs/gemma-results.html#measurements)), HauhauCS artifact, one request, no drafts, `ninfer_bench`, three
repetitions; `bf16`, `k8v4` and `rk4v4` are the means of two runs, which differed by at most 0.9%:

| `--kv-dtype` | empty context | after 10,000 | after 40,000 |
|---|---:|---:|---:|
| `bf16` | 199.8 | 176.3 | 150.4 |
| `int8` | 195.0 | 175.2 | 149.2 |
| `rk8v4` | 194.6 | 175.9 | 149.7 |
| `rk4v4` | 193.8 | 175.5 | 150.5 |
| `rk4v4-e8` | 192.6 | 174.8 | 149.7 |
| `rk2v4-e8` | 185.6 | 167.7 | 144.7 |
| `fp8` | 177.9 | 154.7 | 130.5 |
| `k8v4` | 177.0 | 152.6 | 129.1 |
| `nvfp4` | 176.8 | 149.7 | 125.5 |

The INT8 and INT4 formats decode within 4% of F16 (within 1% after 10,000 tokens); `rk2v4-e8`
loses 4-7%; the FP8 and NVFP4 formats lose 11-17%, already on an empty context, where the cache
reads are few: the RTX 3090 has no E4M3 or E2M1 conversion instruction (sm_89 adds them) and those
decodes run in software. Prefill of 2,048, 10,000 and 40,000 tokens stays within 1.5% of F16 in every
format, the spread between runs.

## Prefix reuse

With the context cache on (the default), a prompt resumes from a state a sequence or the host store
keeps instead of prefilling those tokens again:

- **On its sequence.** A sequence keeps its state when its request ends, and a checkpoint of its
  sliding blocks' rings where the prompt's last user turn closes; the next turn of a conversation
  resumes from either.
- **From host memory.** Before another request takes a sequence, what it held (the conversation's
  end and its checkpoint) goes to an image in pinned host memory: the rings and the full-attention
  values up to its length, in the cache's format (150 MiB for 10,000 tokens in `rk8v4` with the
  assistant, 348 MiB in F16). A prompt on any sequence resumes from the longest image it starts
  with. `--host-kv-mib` (or `--host-cache-mib`) sets the store, 8 GiB by default, pinned at
  startup in 8 MiB pages; the least recently used images go first, and a conversation's prefixes
  shorter than 1,024 tokens are not kept. The copies queue on the GPU's stream behind the work
  before them, so no sequence waits for the host.
- **Shared prefixes.** A prompt chunk also ends where the frontend marks a prefix other requests
  share (the end of the leading system messages, of the tool declarations, a declared cache
  boundary), and the state there goes to an image too when saving it and copying it back (at
  12 GB/s each way) take less time than computing its tokens again at the measured prefill rate
  (0.2 ms a token until 4,096 tokens are measured): about 90 tokens on in `rk8v4`, 220 in F16 with
  the assistant. Before its first chunk a prompt can pick up a longer prefix another request
  just stored, even if it already loaded a shared system message. A disposable request (a decision read) leaves no image of its end.
- **Documents, files and slots.** A long last message also keeps a state inside it, where a later
  prompt with the same document and another question resumes; images go to a disk tier, a prefix
  cache file and session slot files ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)).

A sliding-window state cannot be cut back at will: the rings at a position hold the window before
it, and each block's window reaches further back through the blocks below. A prompt therefore
resumes only where a state was kept (a sequence's end, its checkpoint, a stored image), not at an
arbitrary common prefix. A sequence's own state can go back a little: a next prompt that departs
from what the sequence read after its last prompt (a reply the template renders otherwise) resumes
where it departs, the sequence taken back there, while its rings still hold that position's window.

A turn that a stop string ends is the exception. Its state has read the tokens the cut removed, so
the sequence goes back to where the stop string's match began, the state its visible text
continues. With the assistant the rings hold 1,280 positions for a window of 1,024, so that
position's window is still in them while the sequence has written at most 256 positions past it,
less a round's drafts. Without the assistant the rings are as wide as the window: from the token
that begins a match, each decode step first keeps the rows it overwrites (up to 32 steps, 6 MiB a
sequence in F16), and the turn puts them back when the stop string ends it. The full-attention
rows are kept by position. The next prompt resumes there when it repeats the reply's tokens, as a
client that sends token ids does: on an RTX 4090, after a reply of 184 tokens that a stop string
cut at its 179th, the next request reused 209 of its 217 tokens, as after a reply that its output
limit ended there, with and without the assistant. A chat request with thinking off, the default,
renders the reply anew after a generation prompt whose last tokens the history does not carry, so
the next prompt resumes from the checkpoint at the last user turn whatever ended the reply.

## Speculative decoding with the assistant

The assistant drafts from the token the next position takes (the anchor) and the target's
final-normed hidden state before it: each step projects [the target's scaled embedding of the last
token; the hidden state] to width 1024, runs its four blocks at the anchor's position with queries
only, over the keys and values the target holds (its sliding-window blocks the target's last
sliding block's window, its full-attention block the target's last full-attention block), and takes
the argmax of its head as the draft; the post-projection of its final state is the next step's
hidden state. The chain runs from one CUDA graph per batch and width.

With `--spec mtp --draft-min-p P`, verification keeps the prefix through the first proposal whose
absolute probability under the assistant is at most P. For sampled proposals this uses the
chosen token's probability under the original logits. A single row with a single-device draft head
in a CUDA graph skips the remaining assistant steps on the GPU. Eager execution, batched rows and
a divided draft head trim the prefix after drafting. The default floor is zero.

On an RTX 3090 at 350 W, the QAT Q4_0 26B-A4B model served 14 requests, one at a time, of up
to 400 output tokens with an 8-token context lookup. For two greedy drafts, throughput in the
order zero / 0.5 / 0.5 / zero was 307.19 / 311.95 / 311.93 / 307.29 tok/s. At four drafts,
zero and 0.5 gave 285.71 and 309.17 tok/s for greedy decoding, 285.42 and 311.84 tok/s with
Gumbel sampling (temperature 0.7, top-k 20, top-p 0.95). Each pair produced the same 14 texts.
Three greedy requests at each width and two sampled requests slowed down. The largest drops
were 0.6%, 0.4% and 0.8% respectively.

The target then runs the anchor and the drafts of every speculating request as decode rows of one
pass: a request decoding alone takes the configured drafts, two or three decoding at once take one
draft each, and four or more decode plainly (see the measurements below). The
rows' logits are bit for bit those of decoding the same tokens one at a time, and the acceptance
draws each position as the request samples (greedy or the request's seeded sampler, penalties and
grammars included), keeping drafts while they equal the draw; the first difference, or the token
after the last draft, is the target's own draw. The output is therefore the one plain decoding
gives. `--adaptive-mtp` lets the round width follow each request's draft survival, and
`--lookup-ngram N` proposes what followed the last N tokens' earlier occurrence instead of the
assistant's guess when there is one, up to `--lookup-draft-tokens` drafts (7 by default and at most)
whatever the assistant's rounds draft.

A [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter trained for this model can take the assistant's place:
`--spec dspine --draft-model PATH --draft-tokens N` (1 to 7) loads it, and the assistant stays
unloaded. Its rounds verify the same way, and `--draft-min-p P` verifies through the first draft
whose confidence is at or below P. No DSpine drafter for Gemma 4 is published yet.

### DFlash and DSpark drafters for the 31B

The 31B artifact can also carry z-lab-layout block drafters as its `dflash` and `dspark`
components ([DFlash](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#gemma-4)): `--spec dflash --draft-tokens N` or
`--spec dspark --draft-tokens N` (1 to 7) drafts with one of them in the assistant's place, and
the output stays the one plain decoding gives. Both drafters have five layers over six of the
target's 60 blocks and draft from one forward pass a round; `dspark` adds a Markov head that
conditions each draft on the previous one. With `--gumbel-sampling` a sampled request's DSpark
draft is the drafter's draw among its 16 candidates under the target's keyed noise, after the
request's top-k, top-p and min-p cut them
([coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding));
DFlash, which has no such head, drafts each column's best candidate. Converting the heretic 31B in
mradermacher's i1-IQ4_XS GGUF with manateelazycat's heretic DFlash drafter and Hikari07jp's DSpark drafter (trained on the
original 31B). The heretic release's chat template is an older copy of Google's, without its
fixes for tool-calling turns, so the template comes from the 31B release:

```bash
hf download coder3101/gemma-4-31B-it-heretic config.json tokenizer.json tokenizer_config.json \
  generation_config.json --local-dir models/gemma4-31b-heretic/hf
hf download google/gemma-4-31B-it chat_template.jinja \
  --revision 842da3794eaa0b77d5f08bae87a17459d91ff475 --local-dir models/gemma4-31b-heretic/hf
hf download mradermacher/gemma-4-31B-it-heretic-i1-GGUF gemma-4-31B-it-heretic.i1-IQ4_XS.gguf \
  --local-dir models/gemma4-31b-heretic
hf download manateelazycat/Gemma-4-31B-IT-Heretic-Draft-DFlash config.json model.safetensors \
  --local-dir models/gemma4-31b-heretic/dflash
hf download Hikari07jp/DSpark-Gemma-4-31B-draft config.json model.safetensors \
  --local-dir models/gemma4-31b-heretic/dspark

python -m tools.convert --model models/gemma4-31b-heretic/hf --recipe gemma4_gguf \
  --components text,dflash,dspark \
  --source gguf=models/gemma4-31b-heretic/gemma-4-31B-it-heretic.i1-IQ4_XS.gguf \
  --source dflash=models/gemma4-31b-heretic/dflash --source dspark=models/gemma4-31b-heretic/dspark \
  --name Gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark --device cpu \
  --out models/gemma-4-31B-it-heretic-i1-IQ4_XS-dflash-dspark.ninfer

ninfer models/gemma-4-31B-it-heretic-i1-IQ4_XS-dflash-dspark.ninfer --prompt "..." \
  --spec dspark --draft-tokens 3
```

The conversion takes 87 seconds and writes one 18.9 GiB file, published as
[WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-all](https://huggingface.co/WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-all):
the GGUF's blocks as stored and each drafter's projections as Q8_G32 rows (1.5 GiB each). A run
loads only the drafter it names: the weights take 15.6 GiB on the GPU without one and 17.1 GiB with
DFlash or DSpark, whose Markov tables, of which a round reads its anchors' and candidates' rows, stay
in 256 MiB of pinned host memory that the GPU reads; the drafter's rings, features and workspace
take 245 MiB at `--max-context 4096`.

Five greedy answers of up to 256 tokens from the `ninfer` CLI on an RTX 3090 (`--no-thinking
--max-context 4096`, a CUDA 13.4 build); every speculative answer is byte for byte the plain one:

| Decode tok/s | plain | dflash, 7 drafts | dspark, 7 | dflash, 3 | dspark, 3 |
|---|---:|---:|---:|---:|---:|
| Python function with doctests | 45.1 | 113.3 | 111.8 | 95.3 | 100.3 |
| Explanation of RoPE | 45.1 | 53.3 | 56.3 | 68.2 | 69.7 |
| Translation into French and German | 45.3 | 48.2 | 46.7 | 58.5 | 56.4 |
| Short story in Russian | 45.1 | 30.7 | 30.6 | 40.1 | 40.1 |
| First 25 primes and their sum | 45.1 | 154.3 | 161.0 | 108.1 | 109.6 |

A round costs about 47 ms with 7 drafts and 36 ms with 3, against 22 ms for one plain step: the
target verifies 8 or 4 rows of IQ4_XS blocks in one pass. Seven drafts pay on code and other
predictable text (5.2 to 7.5 tokens a round); on English prose the drafters keep 2.0 to 2.7
tokens a round, where three drafts are faster. Both drafters were trained on English-heavy data:
on the Russian story they keep 1.44 tokens a round, and plain decoding is faster. Five drafts fall
between (dflash: 99.8, 58.7, 51.9, 33.1 and 130.3 tok/s in the table's order). With `--spec
dspark`, `--draft-min-p P` ends a round after its first draft whose confidence is at or below P:
at P 0.3 and 7 drafts the explanation decodes at 59.8 tok/s and the Russian story at 37.6, the
others as without it. The command line refuses `--draft-min-p` with `--spec dflash`, and Gemma 4
refuses `--draft-confidence` and `--draft-experts`, the DSpark options of DeepSeek-V4.1 and
Inkling 2. Through `ninfer-serve`, a request with a tool and the follow-up after the tool's
response return the same call and the same answer with `--spec none` and with either drafter at 3
and 7 drafts.

Ten chat requests one at a time to `ninfer-serve` (code in Python and C++, an explanation, a
summary of a 1,000-token source excerpt, a factual question, a translation, a math word problem, a
story, a Russian answer, and a 13,600-token source excerpt to describe), 384 generated tokens each,
on the same RTX 3090. Every configuration generates the same tokens (3,664 greedy, 3,672 sampled):
the drafts change how many tokens a pass commits, not which.

| Decode tok/s | greedy | 13,600-token prompt | sampled (T 1, top-k 64, top-p 0.95) |
|---|---:|---:|---:|
| plain decoding | 209.1 | 186.0 | 207.9 |
| `--draft-tokens 1` (acceptance 0.81) | 280.1 | 240.2 | |
| `--draft-tokens 2` (0.70; 0.63 sampled) | 290.7 | 241.9 | 270.6 |
| `--draft-tokens 3` (0.62; 0.55 sampled) | 293.7 | 229.2 | 268.0 |

llama.cpp `23b0202`'s `llama-server` with the same GGUF and drafter (`--spec-type draft-mtp`,
thinking off) decodes the same greedy requests at 131.4 tok/s plainly, 186.4 with one draft, 201.6
with two and 195.2 with three (acceptance 0.79, 0.70, 0.61).

Without a floor two drafts decode best: within 1% of three on short prompts, ahead after long ones
and when sampling. `--adaptive-mtp` with three drafts kept all three on this set (293.7), and
`--lookup-ngram 8` at three drafts a round found little to copy (292.9). On the corpus
continuation of `ninfer_bench` (`-pg 10000,256;40000,256`), where the source text repeats, two
drafts decode at 236.1 tok/s after 10,000 tokens and 210.1 after 40,000 (plain: 190.4 and 162.2).

A context lookup drafts seven tokens a round by default (`--lookup-draft-tokens`), whatever the
assistant drafts. Beside two drafts, `--lookup-ngram 8` decoded a request to repeat a 2,000-token
text word for word at 466.3-474.9 tok/s against 298.7-304.8 with the assistant alone (RTX 3090 at
350 W, device experts, greedy, thinking off, two server starts each, December 5, 2026); a story, a
Python function and a summary of a 2,000-token text decoded within 0.3% of the assistant alone, the
same bytes. At two drafts a round the copy decoded at 358.0, and `--lookup-ngram 4` cost 7% on the
Python function (287.0 against 308.5).

26B-A4B drafts with its assistant by default with host or disk experts, and with device experts at
`--max-concurrency 1` on one GPU: up to six tokens a round, which ends at the first draft at or
below probability 0.9 (`--draft-min-p`). Over ten requests of up to 512 tokens (code, summaries,
reasoning, stories in Russian, JSON; greedy or sampled; INT8 KV, a context of 32,768, no context
lookup, two runs each with the same texts, 2026-12-15) an RTX PRO 4500 Blackwell (200 W) decoded, by
drafts and floor, 367.2 tok/s (2, none), 369.9 (2, 0.8), 388.7 (4, 0.5), 399.6 (4, 0.8), 410.1 (6,
0.8), 415.0 (6, 0.9) and 407.3 (7, 0.8); no request was slower at six drafts and 0.9 than at two.
With host experts and 9,600 MiB of that card free, the same requests decoded at 242.5 tok/s (3
drafts, no floor), 246.7 (3, 0.5), 260.5 (4, 0.9), 253.2 (6, 0.8) and 269.0 (6, 0.9), each faster at
six drafts and 0.9 than at three.

With device experts it also uses `--lookup-ngram 8`, which cost 0.5% on the 14 prompts below
(640.8-641.2 against 637.5 tok/s on an RTX 5090, the same answers); it was not measured on the 31B
or with host or disk experts, whose default adds none. The assistant takes device memory that a
start without it leaves to the context; `--spec none` leaves it out.

26B-A4B, 14 prompts of up to 400 greedy output tokens, int8 KV, one request on one GPU,
December 8, 2026. Each cell gives aggregate decode tokens per second for one server start.
The baseline is master after PR 705. The revised build includes the
[grouped expert products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) and the device default above. The reasoning and
answer bytes matched on every prompt across both builds and all three settings.

| Setting | RTX 3090 baseline | RTX 3090 revised | RTX 5090 baseline | RTX 5090 revised |
|---|---:|---:|---:|---:|
| `--spec none` | 201.8 | 193.9 | 457.2 | 456.1 |
| Automatic | 190.3 | 253.0 | 456.9 | 635.9 |
| `--spec mtp --draft-tokens 2` | 215.8 | 251.6 | 589.5 | 640.3 |

The two baseline settings without an explicit drafter both decoded without drafts. On the RTX 3090
their rates differed by 11.5 tok/s across the two starts.
In a repeat in revised/baseline/baseline/revised order, the same RTX 3090 measured
186.5/189.0/188.7/188.1 tok/s without drafts and 252.0/189.4/188.8/251.6 with automatic
drafting. The RTX 5090 measured 457.3/457.8/457.8/457.4 and 637.2/457.8/457.5/636.6,
respectively. Every prompt matched across the four runs in each setting.

A round of three drafts costs about two decode steps of GPU time (an `nsys` trace at 512 tokens of
context: the verification pass 8.0 ms against 4.7 ms for one token, the three draft steps 1.3 ms).
Most of the verification's extra time is the routed experts: four tokens touch about three times
as many experts as one, and their weights are read once per pass.

With several requests decoding the verification's extra rows route to ever more experts, so the
round drafts shrink as requests join (same streams as above, `--spec mtp`, tok/s together):

| Streams | plain | with the assistant |
|---|---:|---:|
| 1 | 208.4 | 295.5 with three drafts, 291.8 with two |
| 2 | 310.1 | 370.0 with one draft each (332.5 with two, 330.0 with three) |
| 3 | 354.7 | 365.7 with one draft each |
| 4 | 397.2 | 387.6 with one draft each, so four or more decode plainly |

## Structured output

A request with `response_format` or another constraint of
[Structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output) (with `--structured-output`) samples under its
grammar's token mask; beside tools the response is the format's text or calls in Gemma's own
markup, with declared names and free-text arguments. Strict tool arguments are refused, since that
markup has no grammar for a schema's arguments here. The mask of its next token is computed on a thread of its own from the grammar's state
after the last accepted token, while the GPU runs the decode step that produces the token's
logits: the step does not wait for the mask, and a row whose mask is late keeps its logits and is
sampled once the mask is ready, while the other requests go on. With `--spec mtp` such a request
also drafts while its masks take at most 4 ms: a speculative round fills one mask per draft
position in parallel while the verification runs. A request whose masks cost more decodes without
drafts, its next mask starting as soon as a token is accepted, and drafts again once they are
cheap. A single mask over 5 s, or a grammar with no admissible token, fails the request with an
explicit error.

String length bounds (`minLength`, `maxLength`) compile to a counted repetition whose masks do
not depend on the count, in or out of `anyOf`: with Qwen3.5's 248,070-token vocabulary a schema
with strings of `maxLength: 200` and `maxLength: 2800` compiles in 81 ms instead of 24.8 s, and
its masks inside the strings take 0.04 ms instead of 70-96 ms (one Apple M-series core; Gemma's
262,144-token vocabulary was not measured).

Every decoding request must make progress: one that accepts no token for 120 s fails with
`inference request made no progress for 120 s` instead of holding its sequence. A prompt that waits
for its turn is not measured: prompts take their steps between decode rounds, text prompts several
in one pass ([serving](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)).

## Images and video

`--vision` loads the artifact's vision tower; the requests then take images and videos as the
[serving protocols](https://iamwavecut.github.io/ninfer-all/docs/serving.html) and the [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) accept them. Each picture, and each sampled
frame of a video, is a media unit that becomes soft tokens in the prompt, as the release's
processor lays them out:

- **Preprocessing.** A unit is resized (bicubic with antialiasing, aspect kept) to the largest size
  whose sides are multiples of 48 pixels and whose 16 x 16 patches pool 3 x 3 into at most its
  budget of soft tokens: 70, 140, 280, 560 or 1120. An image takes 280 (`"detail": "low"` 70,
  `"detail": "high"` the `--vision-max-merged` bound, which is rounded down to a budget and defaults
  to 1120); a video gives 32 frames sampled evenly over its length, 70 soft tokens each.
- **Prompt.** An image becomes `<|image>`, its soft tokens and `<image|>`; a video one such run per
  frame (its tokens `<|video|>`), each after the frame's `mm:ss` timestamp.
- **Tower.** The patch projection plus learned x and y position rows; 27 blocks (sandwich RMS norms,
  16 heads of 72 with Q and K norms, a V norm without gamma and 2-D RoPE that turns half of each
  head by the patch's column and half by its row, unscaled attention over the unit's own patches,
  GeGLU 4304); the 3 x 3 average, times sqrt(1152), standardized, RMS-normalized and projected to
  the text model's width 2816. The soft tokens replace their placeholders' embeddings unscaled.
- **Attention in the text model.** In the sliding-window blocks the soft tokens of one unit see
  each other in both directions (the release's `use_bidirectional_attention: vision`); the
  full-attention blocks stay causal. A prompt chunk never splits a unit.
- **Prefix reuse.** A unit is identified by its content and budget: a follow-up turn over the same
  pictures reuses the held prefix, pictures included, and a different picture in the same place
  does not match.

`--vision-residency` places the tower:

| Residency | Tower | Device memory | Encoding |
|---|---|---|---|
| `resident` (default with device experts and the 31B) | on the device | 1.07 GiB | CUDA kernels and cuBLAS |
| `overlay` (default with host or disk experts) | blocks in pinned host memory, 1.07 GiB of RAM | a two-block window and the small parts, about 0.14 GiB | the same kernels; each block uploads while the one before computes |
| `cpu` | FP32 copy in host memory, 2.1 GiB of RAM | none | CPU threads (AVX2 and FMA when the CPU has them); `--vision-max-merged` defaults to 256, so a unit takes at most 140 soft tokens |

The device tower multiplies BF16 matrices by BF16 inputs into FP32 results over an FP32 residual;
the streamed tower gives the same soft tokens bit for bit. The CPU tower computes in FP32
throughout. One encode runs at a time per process.

On the GPU the input patches and the final soft tokens share a buffer. Pooling reuses space from
the last transformer block. This applies to resident and streamed weights.

Encoding time on an RTX 3090, the `cpu` residency on the same host's 4-core i3-12100F (AVX2); a
request's `vision` time in the request log, after the server's warm-up:

| Media | Soft tokens | `resident` | `overlay` | `cpu` |
|---|---:|---:|---:|---:|
| a 768 x 512 picture | 260 | 71 ms | 76 ms | 4.5 s (126 tokens) |
| the same, `"detail": "low"` | 60 | 15 ms | 47 ms | 2.1 s |
| the same, `"detail": "high"` | 1,080 | 410 ms | 414 ms | |
| two 640 x 384 pictures | 2 x 252 | 123 ms | 127 ms | 9.5 s (2 x 135) |
| a 640 x 360 video, 32 of its 40 frames | 32 x 66 | 411 ms | 417 ms | 76.4 s |

The overlay's uploads (the blocks' 1.02 GiB per encode) cost little beside a large unit and
dominate a small one. A follow-up turn over the same picture reuses it without encoding (274 of its
496 prompt tokens held).

## Expert residency

`--expert-residency device` keeps the routed GGUF banks on the GPU. `host` keeps them in pinned host
memory and `disk` in the artifact's files, read through the OS page cache. Both run the experts
with the resident kernels and outputs (top-8 GeGLU, the 704-wide middle, the dense branch and the
sandwich norms) on the GPU, except the share of decode and verification misses that CPU threads
compute (the CPU share below). A 12 GB card runs the model this way; the GPU holds 1.7 GiB of other
weights instead of 13.7 GiB. Host experts the pinned block cannot hold (`--expert-host-mib`, or a
host that cannot pin them all, such as Windows past about half its RAM) are copied from locked
host memory while it holds them (`--expert-locked-mib`) and past that read from the artifact's files
as disk experts are, with the same results; by the routing profile they are the rarest ones.

```sh
ninfer /models/gemma4.ninfer --expert-residency host
ninfer /models/gemma4.ninfer --expert-residency disk --expert-cache-mib 0
```

With disk experts, `--expert-mirror` spreads the reads over a second drive and `--expert-direct`
lets the drive write the experts into device memory ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

Experts reach the GPU through the shared transport (`core/expert_delivery`):

- **Layer banks.** A prompt chunk's experts missing from the cache (and decode's, without a cache)
  land in a whole-layer bank laid out like the resident bank, each expert at its index, so
  consecutive experts arrive in one copy. Two banks let the next layer of a prompt chunk arrive
  while the current one computes (one bank where memory is short). Each prompt chunk needs nearly
  every expert of every layer, so a longer prompt runs its chunks in spans (below) and the expert
  bank crosses the bus about once per span; prompts take the resident chunks of up to 2048 tokens.
  Between prompts the banks serve as cache slots: once two passes have run without a prompt chunk,
  a decode or verification miss that the cache does not admit enters a free slot of a lent bank,
  else the slot of its least routed expert the call does not route, and stays there for later
  calls. The next prompt chunk reads those slots as misses and takes back the bank it fills.
  When a call routes every expert without CPU operands and the engine has seen the next layer
  in an earlier pass, it also takes back the other bank to start that layer's transfers.
- **Prompt spans.** A prompt step of host or disk experts runs up to eight chunks (16,384 tokens),
  four or two, within `--max-context`, block by block: every chunk of the span passes a block
  before any passes the next, so the block's bank is filled once for the span while the next
  block's bank arrives. Each chunk computes the bits it would alone, so the outputs equal
  chunk-by-chunk and resident execution. The span keeps its chunks' residual streams (FP32) and
  normalized inputs (BF16) between blocks, 264 MiB for 16,384 tokens of the 26B. Beside the
  automatic cache it borrows them from the cache while it runs and takes at most an eighth of the
  cache and the banks together (a span the cache cannot lend to at that moment runs chunk by
  chunk); beside a fixed `--expert-cache-mib` they stay in the workspace, at most half the memory
  left. Where the cache would hold every expert a chunk copies nothing, so prompts run chunk by
  chunk; so they do where a span's other chunks would copy less than its rows displace from the
  automatic cache. The startup log names the span (`prompt chunks of 2048 tokens block by block in
  spans of 16384 tokens`). A span is one prompt step: other requests decode before and after it,
  not between its chunks, and a request is cancelled and reports its progress at its end. A step
  that reaches an image or a video frame takes one chunk, a span runs alone (not in a [shared
  prompt pass](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#execution-behavior)), and a message checkpoint moves to a span's end
  ([prefix reuse](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)). Measured: [prompt spans with
  host and disk experts](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html#prompt-spans-with-host-and-disk-experts).
- **Cache.** `--expert-cache-mib` (default: what is free after startup) holds the experts decode and
  verification route most, by the expert tier every MoE family with host or disk experts shares
  ([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)). Its slots form a pool for each size
  of expert: the layers whose experts need the same room share one, each layer about as many slots
  as any other, so a model of mixed formats spends no slot bytes on room its experts lack. A miss
  the GPU copies takes a free slot of its pool, or the slot of the coldest expert of that pool the
  call does not route when its routes beat that expert's, and every four decode passes a round
  swaps the most routed missing experts in, copied behind the calls. A prompt chunk evicts nothing
  itself: it promotes its most routed experts from the bank into free slots by device copies, up to
  each layer's share of its pool, and its routes join the tier's counts scaled down to the sum a
  decode settles to, so the first decode call after it swaps in the experts the prompt calls for
  and a long prompt does not flush decode's working set. A routing profile (`--expert-profile`,
  else the built-in one of the model family where the build has one) fills the slots at startup
  and seeds the counts. `0` keeps the banks only.
- **CPU share.** Of a decode or verification call's misses that neither the cache nor the layer's
  bank holds, CPU threads compute a share from the stored blocks while the GPU copies and runs the
  rest (`--expert-dma-share`, `auto` by default: the split whose copies and CPU products end soonest
  by earlier calls' times; `--expert-cpu-threads`, one pinned thread per physical core by default,
  at most half the process's CPUs). The CPU computes GeGLU over the [gate; up] rows, the BF16 middle
  quantized as q8_1 and the down rows as the GPU's vector kernels do, into the same 2^-32
  fixed-point sums ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share) describes the arithmetic),
  so outputs do not depend on the split. Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
  Q5_K, Q6_K, IQ4_NL, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and NVFP4 blocks have CPU
  products; other layers copy every miss. An expert the CPU computed takes no slot; the cache's
  rounds decide whether it enters. A decode or verification call of 9 to 64 tokens has a CPU share
  when its experts take the vector kernels ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)); a call on the matrix
  kernel copies every miss.
- **Calls.** Vector decode and verification run the cached pairs, then the block's dense MLP
  while the rest arrive, then the rest; both expert stages add to one fixed-point sum, so outputs
  equal resident execution bit for bit. A prompt chunk runs the dense MLP while its experts
  arrive, then the existing matrix path. On one RTX 3090 with a 4 GiB cache, running the dense MLP
  in that gap instead of before the routing raised decode from 70.5-71.1 to 72.6-72.9 tok/s after
  a 1,032-token prompt and from 71.9-72.3 to 73.8-74.2 after a 6,906-token one, with the same
  text (2026-11-04).
- **Growing KV.** With an automatic cache, the full-attention blocks' value planes and a prompt
  chunk's derived keys, F16 values and mask are backed only as far as their sequences reach (in
  256-position tiles, on devices with CUDA virtual memory management), and the cache takes the rest
  of the device. When the next positions need memory the device lacks beside its 320 MiB graph
  reserve (256 MiB for kernel loading when the graphs are off), the cache gives slots back: it keeps
  its most routed experts, moved by device copies into the slots that stay, and the others leave. A
  reset sequence's rows go back to the device, and the cache takes what is free beyond 256 MiB of
  headroom for the next positions. Startup still checks that every sequence's whole context fits
  beside the layer banks, so a context never runs out of memory: the cache can shrink to no slots.
  An explicit `--expert-cache-mib` and device experts keep the whole KV allocated.

On an RTX 4090 (450 W, PCIe 4.0 x16, CUDA 12.8) with the QAT artifact, host experts, four sequences
of 131,072 positions and three drafts a round, 2026-10-20: commit `5ed86dff9`, which reserves every
sequence's KV (7,410 MiB), cached 3,251 of the 3,840 experts; with the growing KV the cache holds
all 3,840 and 5.4 GiB of the device stays free at startup (a 59-thread CPU pool, before the pool
took half the CPUs). Short answers decoded at 295-413 tok/s before and 288-410 after, and after a
107,074-token prompt at 181 and 180 tok/s, since both caches serve nearly every route. The answers
equal those of an explicit 4,096 MiB cache, whose KV stays whole, token for token with equal log
probabilities. Against `5ed86dff9` they part after 45 to 102 tokens or not at all: the GPU's vector
kernels now round each step of Q4_0's slice products as the CPU does.

Lending the banks needs a cache short of the experts decode routes. On an RTX 4090 with one
sequence of 131,072 positions (2026-10-20, every `--kv-dtype`), the cache held all 3,840 experts
and served every route with or without lent banks, which added 254 slots that nothing used: decode
ran at 0.994-1.004 times `c04ea310`'s speed over 45 measurements (two short prompts twice and a
107,074-token document per format), with the same answers and log probabilities. Cards whose cache
holds fewer experts were not measured.

With host or disk experts and an artifact that carries the assistant, the assistant drafts three
tokens a round unless `--spec` says otherwise ([speculative decoding](#speculative-decoding-with-the-assistant)).
The loader keeps the stored GGUF blocks; nothing is repacked. Startup diagnostics report the cache,
the layer banks, metadata and pinned buffers; runtime expert counters start at zero after warm-up.
Disk residency uses two bounded pinned transfer halves and no application RAM cache. Flash-Next's
`--expert-misses`, `--expert-tail-skip`, `--expert-prefill-buffers` and `--expert-cache-adaptive`
do not apply. Gemma model suspend is unsupported, as with resident experts.

## Gemma 4 31B

The dense 31B converts and runs as the 26B-A4B does, with these differences:

- **The model.** 60 blocks of hidden width 5376: five sliding-window blocks (window 1024, head
  width 256, 32 query and 16 key/value heads) to every full-attention block (head width 512, 32
  query heads over 4 key/value heads, keys used as values), each with a dense GeGLU MLP of width
  21,504 and no routed experts. The weights are the GGUF's Q4_0 blocks with a Q6_K token table,
  16.4 GiB on the GPU.
- **Its own assistant.** Google's QAT assistant for the 31B (four blocks of width 1024 reading the
  target's 5376-wide states), in Unsloth's Q4_0 GGUF (280 MB), drafts as the 26B's does.
- **One GPU.** With no routed experts there is nothing to place in host memory or on disk and
  nothing to divide: `--expert-residency host|disk` and `--tensor-parallel` refuse the model.
- **Four times the cache.** Twice the sliding blocks with twice the key/value heads, and twice the
  full-attention blocks with twice the heads: each sequence's sliding rings take 800 MiB in F16
  (four times the [26B's](#memory-and-context), as for every `--kv-dtype`), and its full-attention
  values 40,960 bytes per context token in F16.

Converting with the assistant and the vision tower:

```bash
mkdir -p models/gemma4-31b/hf
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json \
         processor_config.json; do
  curl -fsSL -o models/gemma4-31b/hf/$f https://huggingface.co/google/gemma-4-31B-it/resolve/main/$f
done
hf download google/gemma-4-31B-it-qat-q4_0-gguf gemma-4-31B_q4_0-it.gguf gemma-4-31B-it-mmproj.gguf \
  --local-dir models/gemma4-31b
hf download unsloth/gemma-4-31B-it-qat-GGUF mtp-gemma-4-31B-it.gguf --local-dir models/gemma4-31b

python -m tools.convert --model models/gemma4-31b/hf --recipe gemma4_gguf --components text,mtp,vision \
  --source gguf=models/gemma4-31b/gemma-4-31B_q4_0-it.gguf \
  --source mtp=models/gemma4-31b/mtp-gemma-4-31B-it.gguf \
  --source vision=models/gemma4-31b/gemma-4-31B-it-mmproj.gguf --name Gemma-4-31B-it-QAT-Q4_0-MTP \
  --out models/gemma-4-31B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer --device cpu
```

The conversion takes about a minute and writes one 17.77 GiB file, published as
[WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-all](https://huggingface.co/WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-all).

The longest `--max-context` that `ninfer-serve` starts with for one sequence on the 24 GB RTX 3090,
context cache on; the first five leave 0.29 to 0.32 GiB free after startup:

| configuration | `--max-context` |
|---|---:|
| `--kv-dtype bf16` | 101,376 |
| `--kv-dtype bf16 --spec mtp --draft-tokens 2` | 87,040 |
| `--kv-dtype bf16 --vision` | 73,728 |
| `--kv-dtype bf16 --spec mtp --draft-tokens 2 --vision` | 59,392 |
| `--kv-dtype int8` | 179,200 |
| `--kv-dtype rk4v4` | 262,144, the model's limit |

Perplexity of the same eight 8,192-token windows of the NInfer source stream as
[above](#quality-and-speed) (65,528 scored tokens), on an RTX 3090:

| `--kv-dtype` | 31B | 26B-A4B |
|---|---:|---:|
| `bf16` | 11.922 | 21.061 |
| `int8` | 11.899 | 21.170 |
| `fp8` | 11.985 | 21.070 |
| `rk8v4` | 11.796 | 20.281 |
| `nvfp4` | 13.267 | 22.465 |
| `k8v4` | 13.030 | 24.096 |
| `rk4v4` | 12.118 | 20.419 |
| `rk4v4-e8` | 12.063 | 19.472 |
| `rk2v4-e8` | 20.360 | 21.937 |

On the 31B `int8` and `fp8` stay within 0.6% of F16 and the formats with INT4 values within 1.6%
(`rk8v4` 1.1% below it); NVFP4 values (`nvfp4`, `k8v4`) cost 9-11%, and 2-bit keys (`rk2v4-e8`)
71%, where the 26B's cost 4%: take a 4-bit format as the 31B's smallest.

Speed on the RTX 3090 (390 W, a CUDA 12.9 build): `ninfer_bench` prefills 2,048 and 8,192 tokens
at 1,324 and 1,214 tok/s and decodes 42.3 tok/s on an empty context; with two drafts a round it
decodes 61.8 tok/s after an 8,192-token prompt of the bench corpus (acceptance 0.51). Three greedy
chat answers of 229 to 384 tokens decode at 42.1 to 42.2 tok/s plainly, 72.3 to 77.6 with one
draft, 94.8 to 109.5 with two and 98.0 to 132.4 with three (acceptance 59% to 96%), each answer
byte for byte the plain one. llama.cpp was not measured on the 31B.

Numerical checks on the 31B artifact:

- The row kernels (the norm, the attention residual and the MLP combine), which hold two float4s
  a thread past width 4096, and the decode attention at the 31B's heads match FP64 oracles at
  widths 5376 and 2816 (`ninfer_gemma4_kernels_test`); the KV formats, the vision kernels and the
  CPU vision tower pass as for the 26B.
- End to end, [`tools/reference/gemma4.py`](../tools/reference/gemma4.py) runs the dense blocks:
  over the first 160 tokens of a WikiText window NInfer's NLL of the 159 targets is 1125.76 nats
  against the FP64 oracle's 1128.34.
- The assistant's three drafts after the greedy anchor of a 32-token prompt are the FP64 oracle's
  (top-2 margins 11.8, 5.6 and 10.4 logits); verifying them in one pass gives the logits of
  decoding them one at a time bit for bit; the prompt route and the decode route agree on all of
  the last 256 greedy tokens past the sliding window (`ninfer_gemma4_assistant_real_test`).
- The vision tower on a 1024 x 1024 picture (256 soft tokens): the device tower within 2.07%
  relative RMS error of the FP64 oracle, every token's cosine at least 0.9965; the CPU tower within
  0.17% and 0.999998 (`ninfer_gemma4_vision_real_test`).
