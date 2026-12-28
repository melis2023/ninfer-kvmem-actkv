# Muse Glimmer 1.5

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is Meta's dense
30-billion-parameter model that reads text, images and video (`MuseGlimmerForConditionalGeneration`,
released on 2026-12-18 under Apache-2.0). NInfer runs it on one CUDA GPU from Meta's
[NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), its weights as
stored, the text model of a [llama.cpp GGUF](#gguf-blocks) in its own blocks, the
[packed INT4 text checkpoint](#packed-int4), or a [BF16 checkpoint](#bf16-checkpoints) such as a
fine-tune, quantised to NVFP4. The family has its executor (`src/models/muse_glimmer`) and Engine core
(`src/runtime/engine/muse_glimmer_core`), with the Qwen3.5 frontend for tokenization, chat
templates, output parsing and the serving protocols.

Five artifacts carry the text model, the vision tower and the release's
[DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):

| Artifact | File | Bytes | Components |
|---|---|---:|---|
| [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` | 19,305,465,860 (17.98 GiB) | `text`, `vision`, `dflash2` |
| [Muse Glimmer 1.5 30B Uncensored NVFP4](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` | 19,308,251,140 (17.98 GiB) | `text`, `vision`, `dflash2`, `ablation` |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all) | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer` | 16,247,476,992 (15.13 GiB) | `text`, `vision`, `dflash2` |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S-NInfer-all) | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S-ninferall-v4.ninfer` | 15,425,387,776 (14.37 GiB) | `text`, `vision`, `dflash2` |
| [Muse Glimmer 1.5 30B GSQ-RCO IQ2_XS](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all) | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer` | 14,608,936,192 (13.61 GiB) | `text`, `vision`, `dflash2` |

The Uncensored artifact adds OpenUncensored's
[runtime ablation](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) as its
`ablation` component; its weights are the same bytes as the NVFP4 artifact's. The GSQ-RCO
artifacts take their text model from ISTA-DASLab's
[GGUFs](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) of 3.00, 2.75 and 2.50 bits a weight
([IQ3_XXS](#gsq-rco-iq3_xxs), [IQ2_S and IQ2_XS](#gsq-rco-iq2_xs-and-iq2_s)), the tower and the drafter from Meta's release.

## Run

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --local-dir models
model=models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
ninfer "$model" --max-context 8192 --reasoning-effort low --max-new 200 \
  --prompt 'What is the capital of France? Reply with only the city name.'
ninfer-serve "$model" --port 8080
```

On a 16 GB card at long context, KVMem with the DFlash2 draft vocabulary (the shortlist
is opt-in with `GLIMMER_DFLASH_SHORTLIST=1`):

```bash
ninfer-serve "$model" --port 8080 \
  --max-context 512000 --prefill-chunk 256 --kv-dtype int8 \
  --kvmem-budget 36834 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 --kvmem-keep \
  --embedding-residency host --device-state-slots 0 --vision \
  --spec dflash2 --draft-tokens 7 --draft-kv-dtype bf16
```

On a 24 GB RTX 4090 the weights take 17.8 GiB of the device with the vision tower and the
drafter (1.7 GiB of them the drafter's; its two selector codebooks, 197 MiB, stay in mapped host
memory; enabling the draft-vocabulary shortlist adds 64.3 MiB on the device). With one
sequence, an F16 cache of 65,536 tokens leaves 3.05 GiB free, one of 131,072
tokens (`configs/muse-glimmer.ini`) 1.98 GiB, and `--kv-dtype sk4v4` at 131,072 tokens 3.70 GiB
(`--memory-plan`). On an RTX 5090, one sequence of 8,192 tokens with prompt chunks of 2,048 takes
508 MiB of workspace without drafts.

## What runs

- **The model.** 52 blocks of hidden width 6656 with grouped-query attention, 32 query heads over 2
  key/value heads of width 128, in groups of four: three blocks attend over a sliding window of
  2,048 positions (the query's own and the 2,047 before it) with NeoX RoPE (theta 500,000), the
  fourth over the whole context without positional encoding. Each block normalizes its queries and
  keys per head without a gain (the queries then times 3.87) and gates its attention output by the
  sigmoid of a projection of its input. Centered RMS norms (gain 1 + w) come before and after the
  attention and the SwiGLU MLP (width 19,968), the residual in FP32. The token rows are RMS-normed
  without a gain before the first block; the untied head's logits are capped,
  20 tanh(0.196 W x / 20), over 202,048 tokens.
- **NVFP4.** In the NVFP4 artifacts, every text matrix keeps its E2M1 codes, E4M3 scales and FP32
  multiplier as stored. A card with FP4 tensor cores (the `120a` build on an RTX 50-series or RTX
  PRO 6000 Blackwell card) gives the MLPs NVFP4 activations scaled by their calibrated input scales
  (W4A4) and the attention and the head BF16 activations (W4A16); every other card runs every
  matrix W4A16. A token's row of the table is decoded from its codes as it is read; `--embedding-residency host`
  keeps the table's 722 MiB in pinned host memory mapped into the GPU, which reads the rows over
  the bus, and the default keeps it on the device ([measurements](#measurements)). The token table
  and the head gain 64 zero rows to a whole number of 128-row tiles. `--nvfp4-w4a16` keeps every
  activation BF16 on any card; `--nvfp4-w4a8-int` runs the blocks' and the vision tower's NVFP4
  matrices on the int8 tensor cores with int8 activations (W4A8), the head W4A16
  ([measurements](#measurements)); `--fast-prefill` does so in prompt passes on Ada cards
  ([fast prefill](#fast-prefill)).
- **GGUF blocks.** In the GSQ-RCO artifact every text matrix keeps the ggml block format its GGUF
  gives it, a format of its own for each of a block's eight matrices. Most products quantize their
  activation to ggml's int8 `q8_1` numbers; the IQ1_M matrices, 13 of the 417, dequantize for more than 64 columns ([GGUF block formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)):
  a block's query, key, value and gate share one quantized input, as do its MLP's gate and up. The
  token table keeps its BF16 words, or its blocks where the GGUF stores blocks. An NVFP4 GGUF (Unsloth's) becomes the
  NVFP4 weights of the previous item, its factors their multipliers. `--nvfp4-w4a16`, `--nvfp4-w4a8-int`, `--fast-prefill` and
  `--draft-gemv-order` do not apply to these matrices.
- **Attention.** Prompt chunks run llama.cpp's tensor-core flash attention, each tile of query rows
  over the key blocks its rows see, and a kernel of its own applies the gate; decode runs a kernel of
  its own with the gate in its merge. On an RTX 3090 or RTX 5090, long INT8 verifications can
  [share a key split across two query rows](#paired-int8-verification).
- **KV cache.** The sliding blocks keep a ring of their window, a round's drafts and 64 positions
  more per sequence in F16. The full-attention blocks keep every position in F16 or in a `--kv-dtype` format
  ([below](#kv-cache)).
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2,048
  tokens (1,024 or 512 on a card without room for them; `--prefill-chunk` up to 4,096), prefix reuse
  across turns and requests, shared prompt passes of several sequences, branched reads for
  [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions),
  structured output, streaming and causal scoring (`ninfer-perplexity`).
- **Drafting.** The artifact's DFlash2 drafter (`--spec dflash2`, 1 to 15 drafts a round) and a
  context lookup (`--lookup-ngram N`), alone or beside each other ([below](#drafting)).
- **Images and video.** The release's 50-block vision tower on the GPU, its blocks resident or
  streamed from pinned host memory ([below](#images-and-video)).
- **Rotation scaling** is refused: the full-attention blocks have no rotary positions, and the
  sliding ones never rotate a distance past their window. Pipeline stages are unavailable.
- **Multiple GPUs.** Use `--devices 0,1 --tensor-parallel` to divide attention, KV and the MLP.
  The first card also holds the head, drafter and vision tower. Use `--tensor-split` to set the
  MLP shares. Summing partial results changes the order of floating-point additions, so greedy
  text can differ from one GPU. See [tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer).

## Prompts and generation

The chat template is the release's own, stored in the artifact. A message is
`<|start|>ROLE to=RECIPIENT<|message|>BODY` closed by `<|eom|>` (the turn goes on) or `<|eot|>`
(it ends). The assistant addresses each message: `self` holds its reasoning, `user` and
`commentary` its visible text, any other recipient is a tool call. The generation prompt ends at
`<|start|>assistant`, so the model writes the recipient itself; NInfer returns the `self` messages
as reasoning and the others as content.

Reasoning effort can be `low`, `medium`, `high` or `xhigh` (the default); the system prompt asks
for a reasoning strength of 8, 32, 256 or 512. `minimal` takes `low`, `max` takes `xhigh`.
`--no-thinking` (or effort `none`) closes an empty reasoning message in the generation prompt,
`<|start|>assistant to=self<|message|><|eom|><|start|>assistant`, and asks for the least
reasoning. A [thinking budget](https://iamwavecut.github.io/ninfer-all/docs/options.html#--thinking-budget) counts the tokens of the
`self` messages; a reached budget appends the guidance, `<|eom|>` and `<|start|>assistant`, and
masks `=self` in the next recipient. The sampler takes the release's temperature 1, top-p 0.95
and top-k 64.

Tool calls follow the release's ATEM markup. The tools are declared in the system prompt; each call
is a message of its own, addressed to the tool:

```text
<|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Oslo</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|>
```

NInfer reads each parameter's text by the type the tool declares for it, as it reads Qwen's calls.
Each result is a `<|start|>tool NAME<|message|><tool_output name="NAME">`
message. With `--structured-output`, strict tools, a forced function and a response format beside
tools constrain the calls with a grammar: a strict call's parameters follow the tool's schema as
XGrammar's `muse_atem_xml` style writes them, and a response format applies to the text after
` to=user<|message|>` ([structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)). A
forced function needs thinking off: its prompt ends inside the call.

## Drafting

The artifacts carry Meta's
[DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) as
their `dflash2` component: five sliding-window layers over the anchor token and 15 mask positions,
a grouped convolution around each branch, a context ring projected from the target's hidden states
after its layers 1, 13, 25, 37 and 49, the target's head and a candidate selector. The selector
takes the head's logits as the release's drafter computes them, without the target's
output_multiplier and soft cap, and reads its best 16 public tokens directly from the head's FP32
output. A round drafts a block of up to 15 tokens in one pass, and the target verifies them in one
call. On an RTX 3090 the drafter's ring, features and workspace take 235 MiB beside its weights.

The drafter reads the head through a draft-vocabulary shortlist, as basalt's DFlash2 drafters do.
`text/output_head` stays on the device, but each round's head projection reads 65,807 listed
rows through an output-row gather: the 65,536 most frequent tokens of a mixed English, Chinese,
chat and code corpus under the model's tokenizer, plus the 256 byte tokens and the model's
control tokens. A further 1,024 context rows follow the list and are filled with the latest
unlisted prompt tokens (up to 768 a prompt) and each round's anchor, the oldest replaced first;
the row map is fixed in size, so CUDA graphs stay valid. The selector's two whole BF16 codebooks
stay in mapped host memory; their 65,807 listed rows (64.3 MiB) are copied once to the device
and read there, while a context row's selector row is read from mapped host memory. This
shortlist is opt-in with `GLIMMER_DFLASH_SHORTLIST=1` when the head is a row-gatherable GGUF
matrix (every block type but PTQ1_0); otherwise (the default) the drafter reads every head row
and the whole codebooks as before.

Without `--spec`, one request at a time (`--max-concurrency 1`) uses 7 DFlash2 drafts on a single
Volta or newer GPU, and 4 on older GPUs and across devices. With [GGUF blocks](#gsq-rco-iq3_xxs) a single
Ampere or newer GPU [adapts the width](#gsq-rco-iq3_xxs) of each round between 1 and 15 drafts
(`--adaptive-mtp`), and an older one uses 3.
The target checks every proposal without a confidence cutoff. A context lookup of 8 tokens
(`--lookup-ngram 8`) proposes where the reply repeats its context. It runs alone if the artifact
has no drafter. At
`--max-concurrency 2` the Engine uses 4 drafts without the lookup. Above 2 it chooses no drafter.
The drafter's block size minus one limits the number of drafts in all cases.

Use `--spec dflash2 --draft-tokens N` for 1 to 15 drafts, or `--spec none` to turn drafting off.
Seven proposals and the current token fit the eight-row verification kernel. Wider rounds can
save more steps on predictable code but cost more on prose.

| GPU | C++ queue | Recurrence | 4,097-token summary | Story | Sampled story |
|---|---:|---:|---:|---:|---:|
| RTX 3090, 350 W | 183.8 / 226.4 | 159.5 / 200.0 | 131.9 / 133.9 | 73.3 / 66.9 | 71.7 / 64.4 |
| RTX 4090, 450 W | 197.8 / 256.6 | 172.6 / 227.4 | 142.6 / 154.0 | 83.7 / 84.2 | 75.3 / 74.9 |
| RTX 5090, 575 W | 372.0 / 464.9 | 354.2 / 445.5 | 280.8 / 305.1 | 152.0 / 148.1 | 144.5 / 151.4 |
| Quadro RTX 6000, 260 W | 100.9 / 123.3 | 86.4 / 102.3 | 72.9 / 72.9 | 40.7 / 37.9 | 38.7 / 36.8 |

Decode tok/s with **4 / 7 drafts**, both with the 8-token lookup and no cutoff, one fresh process
a cell: the NVFP4 artifact, Linux, F16 KV, an 8,192-token context; the RTX 4090 on release
2026-12-19.10, the others on master builds of 21 December 2026. The queue
and the story use `--no-thinking`, the recurrence and the summary high effort; 512 greedy tokens,
the sampled story 384 at temperature 0.7 and seed 7. Seven drafts change these rates by −10.2% to
+31.7%. On a Tesla V100 at 300 W, with a 16,384-token context, low effort and 256 greedy tokens (CUDA 12.9,
22 December 2026), 4 and 7 drafts decode a 4,097-token summary at 37.9 and 38.3 tok/s, code at 52.0 and
59.4 and a story at 31.9 and 33.1, with the same text. The [workload measurements](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/workloads.csv)
hold other widths, cutoffs and INT8 KV.

Drafted runs on two RTX 4090 hosts ended with non-finite logits or a CUDA memory access error
([#1169](https://github.com/iamwavecut/ninfer-all/issues/1169)); the cause is not known. Prompt
attention leaves out keys and values outside a sequence's own prefix and window, so a failed
request cannot reach a later one through unused cache slots.

Concurrent requests share their prompt passes with the drafter. N clients at once, each asking
four questions in turn with 512 greedy tokens an answer, decode in all:

| GPU | Drafts a round | N = 2 | N = 4 | N = 8 |
|---|---|---:|---:|---:|
| RTX 3090 | 4 | 93.0 | 117.7 | 217.7 |
| RTX 3090 | none | 76.0 | 122.2 | 224.1 |
| RTX 4090 | 4 | 150.4 | 192.9 | 377.9 |
| RTX 4090 | none | 101.7 | 201.1 | 391.7 |

With `--gumbel-sampling` a sampled request's drafts are the drafter's own draws under the target's
keyed noise, among the candidates the request's top-k, top-p and min-p keep
([coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)).
On an RTX 5090, 512 tokens after the 4,097-token document with 4 drafts a round (seed 7) decode at
228.7 tok/s at temperature 0.7 (320 drafts accepted in 158 rounds) against 222.3 (315 in 163)
with greedy drafts, and at 241.9 (329 in 150) against 238.7 (327 in 152) at temperature 1.0.

A drafted round verifies its rows with other kernels than a one-token step, and their sums run in
another order, so a greedy reply can change with the draft width where two tokens' logits round to
the same value. For NVFP4 targets, [`--draft-gemv-order`](#single-token-projection-order)
preserves the one-token projection sums at a cost in verification speed.

### Longer copies

With one decoding request, `--lookup-draft-tokens` takes 1 to 127 (default 7).
Sealed KV supports up to 63 because longer calls seal pages before verification ends.
`--draft-tokens` still limits DFlash2 to 15. A match in the context takes priority.
At lookup widths above 15, when the lookup misses and the drafter proposes a full
window, the engine also checks the end of that proposal against the committed
context. A match of at least 12 tokens or the requested n-gram length, whichever
is longer, can extend the proposal. The target checks the combined sequence
within the lookup width and commits only the accepted prefix and its own next token.
A miss or an early rejection can make a wider round slower.

For edits that copy most of the input, keep the model drafter at seven tokens and widen only the
lookup:

```sh
ninfer-serve "$MODEL" --max-context 65742 --max-concurrency 1 --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 --lookup-ngram 8 --lookup-draft-tokens 15
```

Decode tok/s by **DFlash2 drafts / lookup limit** on
[Loopy's four formatted prompts](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/bench/prompts_glimmer.json)
with one `<|begin_of_text|>` before each: 256 greedy tokens with their reasoning, no answer
reserve, F16 KV, a 4,096-token context, one RTX 5090 (575 W, Linux, CUDA 13.4), one run a cell.
The aggregate divides the 1,020 tokens after the first by total decode time.

| Weights | Prompt | Input | Plain | 7 / 7 | 15 / 15 | 15 / 63 | 7 / 127 | 15 / 127 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | Short QA | 166 | 97.5 | 231.6 | 249.1 | 221.0 | 215.2 | 221.0 |
| NVFP4 | Code | 669 | 96.5 | 596.7 | 1307.1 | 2934.2 | 3253.6 | 3838.0 |
| NVFP4 | Postmortem | 2870 | 93.9 | 553.8 | 816.7 | 1637.6 | 1986.3 | 1900.5 |
| NVFP4 | Story | 178 | 97.4 | 219.1 | 237.6 | 230.0 | 206.0 | 230.0 |
| NVFP4 | **All four** | — | 96.3 | 323.5 | 391.7 | 407.2 | 388.0 | 414.1 |
| INT4 | Short QA | 166 | 85.4 | 126.9 | 72.2 | 83.8 | 133.7 | 83.8 |
| INT4 | Code | 669 | 85.2 | 387.7 | 442.1 | 895.5 | 1130.4 | 1215.0 |
| INT4 | Postmortem | 2870 | 83.1 | 355.8 | 338.3 | 596.9 | 879.3 | 726.1 |
| INT4 | Story | 178 | 85.1 | 121.2 | 70.0 | 73.0 | 120.3 | 72.9 |
| INT4 | **All four** | — | 84.7 | 185.9 | 119.9 | 140.7 | 224.5 | 143.6 |

The code and postmortem replies repeat their prompt in the reasoning channel, so those rows measure
copying. On them every column gives the plain output; on the other two 15 / 127 differs from it
from token 39 and 8 on (NVFP4) and 54 and 9 (INT4).

With the server's default answer reserve, on the same card at 65,742 tokens of `int8` KV
(release 2026-12-20.1, one request a cell, **generated tokens / decode tok/s**):

| Request | Input tokens | 7 / 7 (default) | 7 / 15 | 15 / 15 | 15 / off |
|---|---:|---:|---:|---:|---:|
| Conversation | 164 | 1,107 / 215.5 | 1,076 / 216.2 | 1,200 / 249.9 | 1,200 / 253.3 |
| Generate 200 JSON records | 223 | 7,457 / 542.0 | 6,209 / 532.4 | 7,256 / 937.6 | 7,256 / 955.5 |
| Prose | 148 | 1,120 / 161.6 | 1,120 / 161.3 | 1,178 / 152.4 | 1,178 / 152.2 |
| Arithmetic | 362 | 1,181 / 459.9 | 1,181 / 459.5 | 1,160 / 543.3 | 1,160 / 545.1 |
| Edit one of 52 JSON records | 936 | 808 / 633.0 | 808 / 1,056.7 | 797 / 1,155.8 | 797 / 1,004.1 |
| Summary | 4,097 | 330 / 208.3 | 330 / 208.2 | 304 / 198.5 | 304 / 198.9 |

The first three send the
[Basalt benchmark token IDs](https://github.com/jesdga95/basalt/tree/a4cfc94f79/data/bench/museglimmer)
to `/completion`, conversation and prose at temperature 0.6; the others use `/v1/chat/completions`
at low effort and temperature 0.

### Proposal trees

Use `--spec dflash2 --draft-tokens 15 --draft-tree 15` to spend the same verification
budget on several possible continuations. The second number counts proposals across
all branches, from 1 to 31. The first limits their depth. The target also processes
one anchor. The engine considers the selector's top 16 candidates at each step.
It adds the most probable remaining prefix first, using conditional probabilities
within that set. A token can only follow its own parent.

The target uses each node's depth for rotary positions and the sliding window.
Each node attends to the original context and its own ancestors, including itself.
The target selects the next token at each visited node. Only the selected path
enters the KV cache and DFlash2 state. The final target token starts the next step.

Use one GPU, one slot and unsealed F16 KV. The tree disables timed probes. Omit
probability floors and adaptive drafting. Sampling, token penalties,
grammar, banned words and logprobs use ordinary chain verification.

For repeated passages, add `--lookup-ngram 8 --lookup-draft-tokens 127`. A match at
the start of a round takes priority over DFlash2. With a lookup limit above 15,
the engine also checks whether a passage continues the drafter's greedy chain.
If so, the target verifies the chain and the copied suffix together, up to the
lookup limit. Otherwise it verifies the tree. Tokens on separate branches never
form a lookup key.

Aggregate decode tok/s over five requests of 256 greedy tokens (a story, a question, a code edit,
a long context and the 4,097-token document at low effort), F16 KV, one run a cell. **Chain N**
drafts N tokens, **Tree N** has N nodes, **Copy** adds the 127-token lookup to the chain and
**Both** to the tree.

| GPU | Plain | Chain 7 | Tree 7 | Copy 7 | Both 7 | Chain 15 | Tree 15 | Copy 15 | Both 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3090, 350 W | 45.5 | 123.5 | 132.1 | 137.5 | 149.4 | 103.2 | 121.3 | 117.6 | 134.5 |
| RTX 4090, 450 W | 55.7 | 173.6 | 183.5 | 204.5 | 219.4 | 175.4 | 201.3 | 197.6 | 228.8 |
| RTX 5090, 575 W | 95.3 | 273.9 | 292.2 | — | — | 293.4 | 336.8 | — | — |

- Each tree gave the same tokens as the chain of its depth and lookup setting.
- A tree of the chain's size lost up to 2.6% on the code edit and gained on every other request
  without the lookup. A 31-node tree at depth 15 was slower than 15 nodes on all five (296.9 tok/s
  on the RTX 5090).
- The lookup slows requests that do not repeat their input by 1.3 to 9.0%.
- On an RTX 3090 `--nvfp4-w4a8-int` raises plain decode from 45.5 to 50.2 tok/s and lowers Both 7
  from 149.4 to 141.1 and Both 15 from 134.5 to 103.8; it changes the output.

Tokens after the first per second of decode time on the first turns of 80 MT-Bench tasks, 20
CanItEdit tasks and 20 CNN/DailyMail articles
([prompt builder](https://github.com/itsthecsguy/loopy/blob/3aa4200226577c631d4b8bba872f059c1732b044/bench/build_glimmer_eval_prompts.py)),
one RTX 5090 (575 W, Linux, CUDA 13.4), one request at a time, 4,096-token context, no answer
reserve, up to 1,024 greedy tokens:

| Set | Plain | Tree 7 | Tree 7, `--draft-gemv-order` | Both 15 | Loopy 5.6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MT-Bench | 96.15 | 267.65 | 166.38 | 301.65 | 377.86 |
| CanItEdit | 95.42 | 335.01 | 211.46 | 414.04 | 529.53 |
| CNN/DailyMail | 94.79 | 434.81 | 274.88 | 678.82 | 693.09 |
| All | 95.79 | 297.86 | 185.90 | 352.32 | 433.30 |
| Same token IDs as plain | — | 24/120 | 120/120 | 4/120 | — |

The Loopy column is its
[published log](https://github.com/itsthecsguy/loopy/blob/a08324df2dafb5c5fad9bf020375484bc1e57c27/bench/results/glimmer_loopy_5090_eval_w56.json)
with other weights (Q4_K) and activations (INT8), so the columns compare whole configurations and
do not measure answer quality. Most replies reach the 1,024-token limit inside their reasoning.

### Single-token projection order

Use `--draft-gemv-order` to make target verification use the same NVFP4
projection sums as one-token decode. For greedy generation, add the following
options to `ninfer` or `ninfer-serve`.

```bash
--spec dflash2 --draft-tokens 7 --draft-tree 7 --draft-gemv-order
```

This requires one GPU, one slot, unsealed F16 KV and an NVFP4 target with
W4A16 decode. It does not support INT4 targets, integer W4A8 decode or
adaptive MTP. Only the target's verification projections change. Prompt
processing and the drafter retain their configured routes. The verifier
keeps BF16 activations even where Blackwell would quantize them to FP4.
On Turing and newer GPUs, each warp reuses weights across token rows while
keeping the single-token kernel's four FP32 sums per lane and its reduction
order; a block reads a weight once for up to eight rows, and longer copies run
in groups of 16 with a separate tail. On Pascal and Volta, the verifier uses the
same small-column projection as one-token decode in groups of up to eight. The
option does not promise identical text across devices, sampling policies or
prompt configurations.

Every reply measured in this order has the tokens of plain decoding: all 115,147 of the 120 prompts
above on an RTX 5090, and those of six of the prompts on the cards below (the same settings, no
lookup, decode tok/s, **per-request change against plain** in brackets):

| GPU | Plain | Standard tree 7 | Ordered tree 7 | Ordered tree 15 |
|---|---:|---:|---:|---:|
| RTX 3090, 350 W | 46.64 | 131.60 | 56.23 (from −9%) | 39.25 (from −42%) |
| RTX 4090, 450 W | 56.03 | 176.92 | 116.04 | 83.91 |
| RTX 5090, 575 W | 96.12 | 278.14 | 166.26 (+25% to +191%) | 118.84 (−16% to +171%) |

Prefer seven nodes: fifteen were slower on every request on the three cards.

### Fixed draft rounds

Use `--spec dflash2 --draft-tokens 15 --draft-min-p 0 --no-draft-probes` to compare
implementations at the same draft limit. The engine skips timed plain steps and
ignores grammar mask latency when it chooses whether to draft. The option requires
one slot and conflicts with `--adaptive-mtp`. Context limits, output budgets, the
probability floor and reasoning controls still apply. The model can produce different
tokens with a different verification width.

### Cumulative confidence

With one slot and `--spec dflash2`, `--draft-min-joint-p 0.2` multiplies the selector's
conditional probabilities along each proposed prefix, starting at one each round.
These are probabilities among the 16 candidates at temperature one. The product
estimates the confidence in the prefix. It does not predict the target's acceptance
probability exactly. Verification includes the first token that brings the product to
0.2 or less. The target still checks each proposed token. Use a value in [0, 1].
Zero, the default, disables the cutoff. Omit `--draft-min-p` and `--adaptive-mtp` with this option.

Decode tok/s with 15 drafts and `--no-draft-probes`, greedy, no lookup, 256 tokens, one run a cell,
RTX 3090 (350 W, Linux, CUDA 13.4). The document uses INT8 KV and low effort, the others the
[formatted prompts above](#longer-copies) with F16 KV and no answer reserve.

| Prompt | `--draft-min-p 0.5` | `--draft-min-joint-p 0.2` |
| --- | ---: | ---: |
| QA | 87.62 | 95.45 |
| Code | 380.37 | 396.68 |
| Postmortem | 149.29 | 154.78 |
| Story | 100.87 | 103.54 |
| Document | 83.74 | 83.10 |
| All five | 117.39 | 121.50 |

### Paired INT8 verification

With `--kv-dtype int8`, verification of a single sequence on one GPU can share full-attention keys
and values between adjacent query rows after at least 16,384 prefix tokens. Each pair reads and
expands its common splits once, and each row keeps its own FP32 dot products and softmax in the
original order, so the logits do not change. A second grid handles different split boundaries and
the causal tails. The sliding window, shorter prompts and batches of several sequences keep the
single-row path. Rounds of 8 and 16 rows pair on every card; a
[device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) keeps single rows
with `single` in `muse_paired_rows/int8`.

Median time of one target verification in ms, **single rows / paired rows** (Linux, CUDA 13.4,
CUDA Graphs):

| GPU | Prefix tokens | 8 rows | 16 rows |
|---|---:|---:|---:|
| RTX 3090, 350 W | 16,384 | 29.775 / 29.021 | 43.024 / 41.342 |
| RTX 3090, 350 W | 32,767 | 34.600 / 33.070 | 52.601 / 48.915 |
| RTX 3090, 350 W | 64,000 | 43.943 / 40.443 | 70.811 / 63.149 |
| RTX 5090, 575 W | 16,384 | 13.025 / 13.000 | 15.225 / 14.864 |
| RTX 5090, 575 W | 32,767 | 14.557 / 14.485 | 17.943 / 17.208 |
| RTX 5090, 575 W | 64,000 | 17.276 / 16.159 | 23.475 / 21.233 |

Decode tok/s of a 256-token reply after 64,000 tokens, `--kv-dtype int8 --spec dflash2`, single rows /
paired rows, with the same text:

| GPU | 7 drafts | 15 drafts |
|---|---:|---:|
| RTX 4090, 450 W | 87.7 / 92.1 | 67.4 / 72.9 |
| Quadro RTX 6000, 260 W | 31.0 / 33.6 | 20.9 / 21.5 |
| Tesla V100-SXM2 32 GB, 300 W | 30.0 / 31.1 | 22.1 / 23.5 |

## Images and video

This section applies to every artifact with the vision component.

The 50-block vision tower runs on the GPU from its stored formats: the attention and fc2
matrices MXFP8 (decoded to BF16 rows in the workspace), fc1 NVFP4, the rest BF16. It takes 14-pixel
patches of two frames at a time (an image's frame twice), with a 2D rotation and a bilinear table of
positions, window attention in 32 × 32 windows and full attention in some blocks (both in the
engine's flash attention Op, head width 96), then merges 2 × 2 patches into one prompt position. An image is resized to at most 4,096 positions (a quarter at low
detail, `detail: "low"`); `--vision-max-merged N` lowers the bound. A video samples 2 frames a
second, at most 600, and averages 2 × 2 patches of each pair of frames, so a pair takes at most 256
positions, fewer when the clip would fill more than three quarters of the context. The tower runs
on the GPU. With `--vision-residency overlay` its blocks' matrices stay in pinned host memory and
pass through a window of two device slots, each block uploading while the one before computes, with
the same rows bit for bit; `auto` (the default) keeps the tower resident unless it leaves the
requests too little device memory, and then loads it so. `cpu` is refused. Causal scoring accepts
text.

The first projection reads a group of patches. The last projection writes the resulting rows into
the same device buffer. The rows stay there across prompt chunks until another group replaces them.
Only the first GPU encodes the group. Other ranks receive the rows. The tower uses the text
workspace while the prompt residual is live, before the text layers run. The reported encode
peak overlaps the workspace and must not be added to it.

The CLI's workspace figure counts the shared space and the media buffer. On a 450 W RTX 4090
(Linux, CUDA 13.4.92, a 4,096-token context, `--spec none`), sampled every 100 ms with
`nvidia-smi`, a 661-token prompt with an image peaks at 17,947 MiB with the tower resident and
prompt chunks of 2,048 (17,895 MiB at 512), and one with an image and a video at 16,531 MiB with
`--vision-residency overlay`.

```bash
ninfer "$model" --vision --messages examples/cli/messages/image_natural.json
```

On an RTX 3090 a 1,280 × 960 image (1,530 prompt positions) takes 0.68 s through the tower, and
0.002 s when the server meets it again in its
[vision embedding cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache).

## KV cache

The 39 sliding-window layers keep a ring of their window (2,048 positions), a round's drafts and at
least 64 positions more per sequence in F16, whatever `--kv-dtype` says: the ring does not grow
with the context, and a sequence can go back over those 64 positions (a banned word, or a next turn
that departs from the tokens the last one read; see
[structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#banned-words)). The 13
full-attention layers keep every position, 13 KiB a token in F16 (`bf16`, the default, or `fp16`),
or a `--kv-dtype` format of the engine's row codings, per token:

| `--kv-dtype` | Keys | Values | KiB a token |
|---|---|---|---:|
| `int8` | int8, an FP16 scale per 64 | as the keys | 6.7 |
| `fp8` | E4M3, an FP16 scale a row | as the keys | 6.6 |
| `mxfp8` | E4M3, a power-of-two scale per 32 | as the keys | 6.7 |
| `rk8v4` | int8, an FP16 scale per 64 | int4, an FP16 scale per 32 | 5.2 |
| `k8v4` | E4M3, an FP16 scale a row | NVFP4: E2M1, an E4M3 scale per 16 | 5.1 |
| `nvfp4` | NVFP4 | NVFP4 | 3.7 |
| `rk4v4` | Lloyd-Max 4-bit after a Hadamard rotation | int4 | 3.6 |
| `rk4v4-e8` | the nearest E8-lattice point's 4-bit codes after a rotation | int4 | 3.6 |
| `rk2v4-e8` | an E8 root code, 2 bits a value, after a rotation | int4 | 2.7 |

The full-attention layers have no rotary positions, so their keys can be rotated, as Flint's.
`sk4v4`, `sk4v2` and `sk2v2` keep
[sealed pages](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) beside an F16 edge. `bf16p` is refused: it packs BF16
values, and the cache holds F16 ones, which it would not keep. With `ninfer-serve --kv-page-budget N`
the full-attention layers' caches of every sequence share one pool of N MiB instead of one
`--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).

The formats keep the prompt rate, and sealed pages decode faster. After a 64,000-token document
without drafts on an RTX 3090:

| `--kv-dtype` | Prompt tok/s | Decode tok/s | Same 128 greedy tokens as F16 |
|---|---:|---:|---|
| `bf16` (F16) | 859 | 50.7 | — |
| `int8` | 858 | 50.1 | yes |
| `rk8v4` | 858 | 50.2 | yes |
| `rk4v4` | 858 | 50.2 | no |
| `sk4v4` | 850 | 54.6 | no |

Over 80 greedy tokens of a 2,600-token prompt and four short ones (`ninfer_muse_engine_real_test`),
`int8` keeps 72 of F16's tokens on the RTX 3090 and 80 on an RTX 5090, `rk8v4` 55 on both,
`rk4v4` 52 on both, `sk4v4` 80 and 72. On 2,309 scored tokens of WikiText the mean NLL is 1.753163
with F16, 1.749543 with `int8` and 1.762782 with `rk4v4` (RTX 5090).

On an RTX 5090 the newer formats prefill and decode within 2% of F16's rate, and on an RTX 3090
they prefill at F16's rate and decode a 64,000-token document up to 3.5% slower (`nvfp4`).
`rk2v4-e8` raises the mean NLL by about 3%; the others by at most 0.33% over 63,260 tokens:

| `--kv-dtype` | KV at 65,536 | Mean NLL, 8,954 tokens | Mean NLL, 63,260 tokens | RTX 5090, 4,097 tokens: prefill, decode | RTX 5090, 64,000 tokens: first token, prefill, decode | RTX 3090, 64,000 tokens: first token, decode |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (F16) | 920 MiB | 1.909758 | 1.807533 | 9.47k, 116.2 tok/s | 8.4 s, 7.65k, 107.6 tok/s | 49.5 s, 49.2 tok/s |
| `fp8` | 509 MiB | 1.914295 (+0.24%) | 1.806124 (−0.08%) | 9.40k, 115.8 tok/s | 8.4 s, 7.60k, 107.0 tok/s | 49.7 s, 48.1 tok/s |
| `mxfp8` | 515 MiB | 1.913343 (+0.19%) | 1.806443 (−0.06%) | 9.32k, 115.3 tok/s | 8.4 s, 7.64k, 106.5 tok/s | 49.5 s, 49.0 tok/s |
| `k8v4` | 414 MiB | 1.908470 (−0.07%) | 1.806780 (−0.04%) | 9.34k, 115.4 tok/s | 8.4 s, 7.59k, 106.8 tok/s | 49.7 s, 47.7 tok/s |
| `nvfp4` | 319 MiB | 1.911010 (+0.07%) | 1.810121 (+0.14%) | 9.38k, 115.6 tok/s | 8.3 s, 7.67k, 106.9 tok/s | 49.5 s, 47.5 tok/s |
| `rk4v4-e8` | 313 MiB | 1.923467 (+0.72%) | 1.813578 (+0.33%) | 9.29k, 115.2 tok/s | 8.5 s, 7.52k, 106.5 tok/s | 49.8 s, 48.9 tok/s |
| `rk2v4-e8` | 261 MiB | 1.971860 (+3.25%) | 1.865221 (+3.19%) | 9.29k, 114.7 tok/s | 8.5 s, 7.53k, 105.7 tok/s | 49.7 s, 48.8 tok/s |

An RTX 5090 at 575 W and an RTX 3090 at 350 W, a CUDA 13.4.3 build for `75;80;86;89;120a`,
one greedy `ninfer` request per format with 128 new tokens and `--spec none`.
The NLL columns score the first 40,000 bytes and all 277,332 bytes of the WikiText file `00.txt`
in 4,096-token windows at a 2,048-token stride (RTX 5090). Over the engine test's 80 greedy tokens,
`mxfp8` keeps 44 of F16's tokens on the RTX 5090, `fp8` and `k8v4` 38, `nvfp4` 31, `rk2v4-e8` 27
and `rk4v4-e8` 20.

### KVMem

With `--kvmem-budget N` and `--kvmem-gen-reserve R` the 13 full-attention layers keep their
quantized KV in mapped Host planes (`--kvmem-host-mib N`) and gather onto the device a working set
of at most N tokens of history plus R generation tokens. Mean-K page scores over 64-token pages
choose the pages each query attends; `--kvmem-keep` pins the system preamble, tool definitions,
task and brief pages and the sink across selections, and `--kvmem-sessions N` keeps inactive
conversations' KVMem state for reuse.

`--kvmem-prefill-window N` (default 32,768) makes each prompt chunk attend only the last N tokens
(page aligned), the opening preamble pages and the current chunk instead of the whole prefix;
every page is still written losslessly to the Host tier and remains retrievable. The final prompt
chunk runs a probe pass whose query rows select pages with Mean-K, then a second pass that attends
those older pages in front of the recent window, so its first logits and the decode state include
the retrieved history. `--kvmem-prefill-window 0` restores full-prefix prompt attention.

Once the prompt passes the window, windowed chunks also carry forward a bounded set of older pages
that would otherwise leave the recent window: the `--kvmem-keep` structural pages (up to half the
carry cap) and the hot pages from the latest probe (up to 96 pages, 6,144 tokens, by default).
Every half window (16,384 tokens at the default window) a periodic probe pass scores the chunk's own
rows and refreshes that carried set, so later chunks write their KV with the prompt's framing and
retrieved history in view rather than the local window alone. `GLIMMER_PREFILL_CARRY_PAGES`
overrides the carried page cap (0 disables carrying) and `GLIMMER_PREFILL_PROBE_INTERVAL` overrides
the probe interval in tokens.

Decode-time re-retrieval keeps long generations aligned with the current query. The full-attention
query rows of decoded and accepted tokens are captured in a small device ring (verification rows
first into a temporary buffer, copied into the ring when their tokens commit). Whenever the device
window slides, about every `--kvmem-gen-reserve` generated tokens, the Mean-K sums of the blocks
completed since the last selection are computed from the resident F16 rows and the selector is run
again over prompt and generated pages with the last 64 generated tokens' query rows; the refreshed
selection replaces the prompt-end selection (keeping the `--kvmem-keep` structural pages and the
selector's sink/recent pages), and its route is gathered before the next decode step. This lets
pages retrieved for the model's ongoing reasoning replace pages that were only relevant to the
original prompt. `GLIMMER_DECODE_REFRESH=0` disables the refresh, and
`GLIMMER_DECODE_PROBE_ROWS` sets the query-row count (8 to 256, default 64).

The device window is set by `--kvmem-budget` plus `--kvmem-gen-reserve` (38,848 tokens
for 36,834 + 2,048), not by `--max-context`: on a 16 GB card 512K and 256K launches
both hold that device window and the same workspace (631 MiB), while 256K leaves about
1.68 GiB more of the Host KV pages free (3,353 → 1,677 MiB).

## Numerical checks

`tools/reference/muse_glimmer.py` runs the text model in FP64 from the stored NVFP4 words, with the
MLP inputs rounded to NVFP4 as the W4A4 routes round them (`--a4`) or not, and the ablation where
given. On the first 2,310 tokens of the perplexity corpus's `wikitext/00.txt` (2,309 scored) the
engine's mean NLL (`ninfer-perplexity`) stays within 0.13% of it:

| Matrices | Card | FP64 reference | Engine | Difference |
|---|---|---:|---:|---:|
| W4A16 | RTX 5090 (`--nvfp4-w4a16`) | 1.740011 | 1.741242 | +0.0012 |
| W4A4 MLPs | RTX 5090 | 1.750818 | 1.753163 | +0.0023 |
| W4A4 MLPs, Uncensored | RTX 5090 | 1.758232 | 1.759850 | +0.0016 |

On the perplexity corpus's 250,744-token quick set (4,096-token windows, stride 2,048) an RTX 3090
scores 4.49367 (W4A16) and 4.49488 with `--nvfp4-w4a8-int` (+0.027%).

The vision tower runs against `tools/reference/muse_glimmer_vision.py`, an FP64 tower from the same
stored words. Some rows of a real image turn by tens of degrees under any BF16 rounding of the
tower's inputs, the release's BF16 tower's included; the reference's two probes, FP64 runs with
every product's inputs rounded to BF16 or jittered by as much, mark them. On a 54 × 36 patch grid (486 rows), the 227 well-conditioned rows
keep a cosine of 0.999222 or more and a relative RMS error of 0.0092; the 259 others' worst cosine
is 0.547412 against the probes' 0.513488, and all rows' relative RMS error 0.0998 against the
probes' 0.1021. A video's first two frames (44 × 24 patches, 66 rows after the 2 × 2 pool) keep
0.999846 and 0.0095 on 33 rows, 0.990646 (probe 0.982383) on the other 33, and 0.0378 (probe
0.0408) over all.

The Ops' own tests (`ninfer_muse_kernels_test`, `ninfer_muse_vision_kernels_test`, the decode
schedules with a static K in `ninfer_linear_nvfp4_a16_test` at 1 to 129 tokens and in CUDA Graph
replays) pass against FP32 or FP64 oracles; `compute-sanitizer` racecheck and synccheck report no
hazards in the family's kernels, the tower's and the flash attention Op's. The Engine test
(`ninfer_muse_engine_real_test`) passes on an RTX 3090 and an RTX 5090: the KV formats above, prefix
reuse (167 of 175 prompt tokens reused, the same tokens), DFlash2 (87 of 137 drafts accepted in 35
rounds) and automatic drafting with the same tokens as plain decoding, the lookup alone (41 of 49
accepted), Gumbel sampling
with the same tokens for a seed, a thinking budget, plain, strict and forced tool calls, an image
twice (the same tokens from the prepared-image cache), a video and the Uncensored artifact.

## Measurements

For one request, compare [document summaries](#document-summaries) or [code, arithmetic and stories](#drafting).
For a longer reply, see [arithmetic on one RTX 3090](#arithmetic-on-one-rtx-3090).
For a shared server, compare [parallel requests](#parallel-requests). The [matrix formats](#matrix-formats)
table measures other settings and includes runs without drafting.

### Document summaries

**Decode tokens per second.** One GPU per row, at its factory power limit. Bold marks the
highest decode rate in each row. A dagger (†) marks output bytes that differ from 7 drafts
without a cutoff on that GPU and input. The first number is the maximum draft count.
The optional 0.7 is `--draft-min-p 0.7`. It includes the first proposal at or below the threshold
in the verification step. The other columns have no cutoff.

| GPU | Input tokens | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 4,097 | **283.7** | 254.8 | 283.1† | 268.8 |
| RTX PRO 6000 Workstation, 600 W | 64,000 | 227.9 | 246.2 | 199.3† | **282.5** |
| RTX 5090, 575 W | 4,097 | **287.0** | 262.5 | 254.7† | 252.5 |
| RTX 5090, 575 W | 64,000 | 227.0 | 230.6† | 226.9† | **234.4** |
| RTX 4090, 450 W | 4,097 | **160.0** | 154.1 | 146.1 | 153.6 |
| RTX 4090, 450 W | 64,000 | 141.9 | **148.0** | 126.4 | 137.5 |
| A100 PCIe 40 GB, 250 W | 4,097 | **126.9** | 121.4 | 106.0 | 120.0 |
| A100 PCIe 40 GB, 250 W | 64,000 | 121.9 | **131.7** | 102.3 | 119.8 |
| RTX 3090, 350 W | 4,097 | **106.5** | 105.8 | 87.9 | 104.2 |
| RTX 3090, 350 W | 64,000 | 103.7 | **114.2** | 73.6† | 104.5 |
| V100 SXM2 32 GB, 300 W | 4,097 | **52.6** | 50.7 | 44.8 | 49.2 |
| V100 SXM2 32 GB, 300 W | 64,000 | 47.8 | 48.7 | 43.6 | **52.8** |
| Quadro RTX 6000, 260 W | 4,097 | 67.5 | **69.3** | 43.9 | 63.3 |
| Quadro RTX 6000, 260 W | 64,000 | 52.7 | **59.8** | 40.6 | 54.2 |
| Tesla P40, 250 W | 4,097 | 22.0 | **25.1** | 10.5 | 20.4 |
| Tesla P40, 250 W | 64,000 | 19.6 | **23.8** | 11.5 | 20.2 |

- At 4,097 input tokens, 7 without a cutoff led on six cards. The P40 gained 14.1% with the cutoff
  and the Quadro 2.7%. Relative to 7, the geometric mean changes were −2.0% for 7 / 0.7, −21.3% for
  15 and −6.1% for 15 / 0.7. Both 15-draft settings lost on every card, 15 up to 52.3% on the P40.
- At 64,000 tokens, 7 / 0.7 gained 1.6–21.4% on all eight cards (geometric mean +8.4%).
  On the 3090 the target accepted 76 proposals in both cases but checked 85 instead of 132.
  With 15 drafts no card gained without a cutoff (mean −18.7%, down to −41.3%). With the cutoff,
  six cards gained (mean +4.6%, range −3.1% to +24.0%). The 4090 and A100 lost.
- The P40 reached 90 °C. During the 64,000-token tests the driver reported software thermal
  throttling in 3 of 44 samples. No sample showed hardware thermal throttling.

**Other boards.** These results use different power limits or memory sizes. They do not enter
the eight-card comparisons.

| GPU | Input tokens | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 PCIe 80 GB, 300 W | 4,097 | **136.8** | 129.5 | 112.6 | 127.2 |
| A100 PCIe 80 GB, 300 W | 64,000 | 131.7 | **141.5** | 110.2 | 129.7 |
| RTX 3090, 370 W | 4,097 | **106.3** | 105.5 | 87.2 | 104.0 |
| RTX 3090, 370 W | 64,000 | 96.0 | **109.0** | 68.5† | 98.4 |

**Prompt rate and model time.** The range covers the four settings. Times in seconds include
prefill and 128 output tokens, exclude weight loading and use the CLI's rounding. A faster
decode can have little effect on total time. The 3090 at 350 W took 63.1 s with either
7-draft setting on the longer document.

| GPU | Input tokens | Prompt tok/s | 7 | 7 / 0.7 | 15 | 15 / 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 4,097 | 10700–10800 | 0.829 | 0.88 | 0.83 | 0.854 |
| RTX PRO 6000 Workstation, 600 W | 64,000 | 8750–8880 | 7.8 | 7.8 | 7.8 | 7.8 |
| RTX 5090, 575 W | 4,097 | 9540–9570 | 0.871 | 0.913 | 0.927 | 0.932 |
| RTX 5090, 575 W | 64,000 | 7970–8010 | 8.6 | 8.6 | 8.6 | 8.6 |
| RTX 4090, 450 W | 4,097 | 2240–2270 | 2.6 | 2.6 | 2.7 | 2.7 |
| RTX 4090, 450 W | 64,000 | 2020–2040 | 32.5 | 32.4 | 32.4 | 32.5 |
| A100 PCIe 40 GB, 250 W | 4,097 | 1610–1660 | 3.5 | 3.6 | 3.7 | 3.5 |
| A100 PCIe 40 GB, 250 W | 64,000 | 1520–1540 | 43.0 | 43.1 | 42.8 | 43.2 |
| RTX 3090, 350 W | 4,097 | 1110 | 4.9 | 4.9 | 5.1 | 4.9 |
| RTX 3090, 350 W | 64,000 | 1030–1040 | 63.1 | 63.1 | 63.4 | 63.2 |
| V100 SXM2 32 GB, 300 W | 4,097 | 1060 | 6.3 | 6.4 | 6.7 | 6.4 |
| V100 SXM2 32 GB, 300 W | 64,000 | 995.7–1000 | 66.8 | 66.9 | 66.7 | 66.6 |
| Quadro RTX 6000, 260 W | 4,097 | 892.9–899 | 6.5 | 6.4 | 7.5 | 6.6 |
| Quadro RTX 6000, 260 W | 64,000 | 747.1–754.8 | 87.2 | 87.6 | 88.7 | 88.0 |
| Tesla P40, 250 W | 4,097 | 119–121.4 | 39.5 | 39.5 | 46.2 | 40.5 |
| Tesla P40, 250 W | 64,000 | 101.1–101.4 | 639.4 | 637.2 | 642.3 | 637.5 |
| A100 PCIe 80 GB, 300 W | 4,097 | 1800 | 3.2 | 3.3 | 3.4 | 3.3 |
| A100 PCIe 80 GB, 300 W | 64,000 | 1660–1670 | 39.5 | 39.4 | 39.4 | 39.5 |
| RTX 3090, 370 W | 4,097 | 1090–1100 | 4.9 | 5.0 | 5.2 | 5.0 |
| RTX 3090, 370 W | 64,000 | 928.6–970 | 70.2 | 68.9 | 67.8 | 68.4 |

The [document data](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/documents.csv) give each prompt rate, decode rate, model time, draft
counts, planned device memory, driver, CUDA compiler version and output digest. Each cell is
one observation. Small differences can change between runs. The tests measure speed and
output identity, not answer quality.

**Conditions.** The document and server tests used the base 30B NVFP4 artifact, Linux
[2026-12-19.10](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.10),
CUDA 13.4 on Blackwell and 12.9 elsewhere, with FP16 KV and no `--fast-prefill`. The Quadro ran a
master build of 22 December 2026 with CUDA 13.4.
The CLI summarized a prefix of the NInfer documentation in one paragraph with default reasoning.
The counts include the chat template. Each setting used a fresh process with zero reused tokens.
For each card and length all four settings used the same host and prompt.

```sh
ninfer "$MODEL" --messages "$DOCUMENT" --max-context 65536 --temperature 0 --max-new 128 \
  --spec dflash2 --draft-tokens 7 --lookup-ngram 8
```

Set `--draft-tokens 15` for the wider window. Add `--draft-min-p 0.7` for either cutoff column.
These explicit settings also test 7 on the P40, where the default is 4.

### Parallel requests

**Total output tokens per second**, including prompt processing. Each column gives the number
of simultaneous HTTP clients on the same 64-slot server. Bold marks the highest observed rate.

| GPU / clients | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 107.49 | 211.27 | 388.26 | 714.26 | 1251.44 | 1856.43 | **2395.73** |
| RTX 5090, 575 W | 109.34 | 208.17 | 395.93 | 713.78 | 1235.5 | 1761.96 | **2259.54** |
| RTX 4090, 450 W | 61.39 | 108.82 | 202.29 | 345.52 | 528.54 | 597.01 | **631.07** |
| A100 PCIe 40 GB, 250 W | 51.91 | 84.15 | 160.71 | 274.18 | 380.18 | 443.72 | **463.98** |
| RTX 3090, 350 W | 48.9 | 79.05 | 132.79 | 221.97 | 298.66 | 308.51 | **324.82** |
| V100 SXM2 32 GB, 300 W | 18.39 | 37.04 | 67.44 | 123.18 | 178.93 | 229.37 | **231.46** |
| Quadro RTX 6000, 260 W | 30.17 | 54.01 | 95.63 | 150.33 | 157.08 | **170.40** | 169.73 |
| Tesla P40, 250 W | 12.15 | 19.69 | 29.16 | **36.05** | 29.43 | 29.73 | 29.76 |

**Time to first token, p95 in seconds.** Each entry uses the nearest rank among the server's
rounded request times for that group. At low client counts it is the slowest request.

| GPU / clients | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX PRO 6000 Workstation, 600 W | 0.039 | 0.058 | 0.116 | 0.184 | 0.344 | 0.685 | 1.3 |
| RTX 5090, 575 W | 0.044 | 0.089 | 0.129 | 0.208 | 0.395 | 0.763 | 1.5 |
| RTX 4090, 450 W | 0.133 | 0.257 | 0.499 | 0.942 | 1.8 | 3.4 | 6.3 |
| A100 PCIe 40 GB, 250 W | 0.173 | 0.355 | 0.628 | 1.2 | 2.2 | 4.2 | 8.5 |
| RTX 3090, 350 W | 0.276 | 0.536 | 0.98 | 1.6 | 3.1 | 6.0 | 12.0 |
| V100 SXM2 32 GB, 300 W | 0.457 | 0.52 | 1.1 | 1.8 | 3.3 | 6.0 | 12.1 |
| Quadro RTX 6000, 260 W | 0.415 | 0.842 | 1.2 | 2.0 | 3.6 | 6.9 | 14.1 |
| Tesla P40, 250 W | 2.4 | 4.9 | 8.2 | 13.9 | 27.0 | 52.5 | 106.8 |

The 3090 gained 8.8% from 16 to 64 clients while p95 rose from 3.1 to 12 s. The V100 gained
0.9% from 32 to 64 while p95 doubled, and the Quadro nothing. The P40 peaked at 8 clients.
A separate P40 with application clocks set to 544 MHz instead of 1,303 MHz gave 6.27, 9.17,
11.57 and 13.68 tok/s at 1, 2, 4 and 8 clients. The table excludes that board.

```sh
ninfer-serve "$MODEL" --max-context 1024 --max-concurrency 64 --no-prefix-reuse
```

The server automatically disables drafting above two slots, even for the one-client column.
With prefix reuse the 3090 lacked memory for 64 slots at both 1,024 and 512 tokens per slot.
All cards used the same settings. Some server tests used another unit of the same GPU model
at the same power limit as the document tests.

One group per column sent non-streaming requests to `/v1/chat/completions` on localhost.
Each asked for a C++20 bounded queue with a different case number and capacity. Each had
196 input tokens and used temperature 0. All 1,016 requests reached the 200-token cap,
including reasoning and control tokens. The groups produced 203,200 output tokens in total.
Each group's rate divides its output count by the interval from first
send to last response. Clients did not replace finished requests. All groups reached the
requested number of simultaneous decode slots. These rates apply to short requests only.

The [server data](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/requests.csv) include elapsed seconds, aggregate rate, rate per client,
median, p95 and maximum first-token latency in seconds, and peak active and decode-ready counts.
The sum of individual decode rates excludes prefill and uses different time intervals.
Of 504 requests repeated in larger groups, 350 returned identical message objects.

#### Raw completions

Streaming `/completion` requests with 256 greedy tokens a client on one RTX 5090 (575 W, Linux,
release [2026-12-21.1](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-21.1), F16 KV),
each client with an MT-Bench prompt of its own, medians of three runs. The rate counts all generated
tokens from the first send to the last response; the prompt column is the mean time from admission
to the first token.

```sh
ninfer-serve "$MODEL" --max-concurrency 64 --max-context 2048 \
  --no-prefix-reuse --spec none --thinking-answer-reserve 0
```

| Clients | Input tokens | tok/s | Range | Prompt ms |
|---:|---:|---:|---:|---:|
| 1 | 163 | 96.25 | 96.24–96.25 | 31 |
| 2 | 350 | 189.07 | 189.06–189.13 | 46 |
| 4 | 727 | 360.91 | 359.72–361.01 | 62 |
| 8 | 1,405 | 671.15 | 671.10–671.62 | 129 |
| 16 | 3,055 | 1,223.48 | 1,217.99–1,226.64 | 211 |
| 32 | 6,205 | 1,850.33 | 1,814.12–1,855.19 | 414 |
| 64 | 13,767 | 2,387.17 | 2,354.42–2,399.25 | 858 |

The server used 32 slots of 4,096 tokens up to 32 clients. With `--decode-rounds-per-prefill 1` it
decoded at 1,873.21 tok/s for 32 clients and 2,459.82 for 64, whose slowest first token came after
1.598 s instead of 1.916 s. With 64 clients `--nvfp4-w4a16` gave 1,085.56 tok/s and
`--nvfp4-w4a8-int` 1,009.50. The [individual runs](https://github.com/iamwavecut/ninfer-all/blob/master/docs/performance/muse-glimmer/streaming.csv)
compare every sequence with the single-request one: the batch width changes the arithmetic (the
MLP's activations are FP4 from nine rows up on Blackwell), so a request's text can depend on the
requests beside it.

### Arithmetic on one RTX 3090

The [P2 prompt](https://github.com/alesha-pro/Strata/blob/3ab42c3f42caae9b621348fddaffc254471c1150/engine/src/glimmer15/tests/test_serve_e2e.py#L21-L32)
asks for a closed form, a sum and a remainder. Each NInfer run read 362 tokens with no
prefix reuse. All eight stopped naturally with the correct final integer, 258454.
The test did not grade the derivations.

Linux [2026-12-19.11](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.11),
CUDA 12.9, one 350 W RTX 3090, base NVFP4 weights and FP16 KV. Each case used a fresh process,
a 12,288-token context, greedy decoding and at most 3,500 new tokens. Reasoning effort was
`low` except for the last row. Lookup uses eight tokens. All explicit widths omit lookup
unless marked. The W4A8 INT row uses `--nvfp4-w4a8-int`, which changes the arithmetic.

| Setting | Output tokens | Decode tok/s | Draft rounds | Tokens/round | ms/round | Model time (s) |
|---|---:|---:|---:|---:|---:|---:|
| No drafts | 1189 | 46.2 | — | — | — | 26.1 |
| 7 + lookup (automatic) | 1452 | 168.3 | 246 | 5.90 | 35.05 | 9.0 |
| 7 | 1452 | 166.4 | 237 | 6.12 | 36.79 | 9.1 |
| 15 | 1444 | 189.4 | 164 | 8.80 | 46.46 | 8.0 |
| 15 + lookup | 1444 | 186.5 | 166 | 8.69 | 46.61 | 8.1 |
| 15 / 0.7 | 1444 | 188.5 | 181 | 7.97 | 42.29 | 8.0 |
| 15, W4A8 INT | 1120 | 158.5 | 122 | 9.17 | 57.87 | 7.4 |
| 15, xhigh effort | 2979 | 150.2 | 415 | 7.18 | 47.78 | 20.2 |

The two per-round columns divide the output count after the first token and the decode
time by the number of draft rounds. They include the cost of five fallback steps per request.
The model time includes prefill. The fastest decode and shortest request differ because
output lengths vary. For the 15-draft row, use the P2 text in a single user message.

```sh
ninfer "$MODEL" --messages "$P2" --max-context 12288 --temperature 0 --max-new 3500 \
  --reasoning-effort low --spec dflash2 --draft-tokens 15 --draft-min-p 0
```

### Matrix formats

One greedy `ninfer` request a row with a document of the given length and 128 new tokens
(`--max-context 65536 --temperature 0`, F16 KV, no drafts), every card at its default power limit,
builds of 2026-12-19, the Quadro's of 2026-12-22:

| Card | Matrices | Input tokens | First token | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|
| RTX 5090, 600 W | W4A4 MLPs (default) | 4,097 | 0.42 s | 9,800 | 117.1 |
| | | 64,000 | 8.0 s | 7,970 | 109.0 |
| | `--nvfp4-w4a16` | 4,097 | 1.1 s | 3,590 | 116.4 |
| | `--nvfp4-w4a8-int` | 4,097 | 1.0 s | 3,910 | 111.4 |
| | | 64,000 | 17.7 s | 3,620 | 103.9 |
| RTX 4090, 450 W | W4A16 (default) | 4,097 | 1.7 s | 2,370 | 68.2 |
| | | 64,000 | 28.9 s | 2,210 | 65.0 |
| | `--fast-prefill` | 4,097 | 1.3 s | 3,050 | 68.1 |
| | | 64,000 | 22.7 s | 2,820 | 65.0 |
| RTX 3090, 350 W | W4A16 (default) | 4,097 | 2.9 s | 1,400 | 54.6 |
| | | 64,000 | 49.6 s | 1,290 | 49.2 |
| | `--nvfp4-w4a8-int` | 4,097 | 3.1 s | 1,340 | 59.9 |
| | | 64,000 | 52.7 s | 1,210 | 53.6 |
| Tesla V100-SXM2 32 GB, 300 W | W4A16 (default) | 4,097 | 3.8 s | 1,080 | 20.7 |
| | | 64,000 | 62.9 s | 1,020 | 20.3 |
| Quadro RTX 6000, 260 W | W4A16 (default) | 4,097 | 4.6 s | 888 | 32.6 |
| | | 64,000 | 85.7 s | 747 | 29.5 |

On the RTX 3090 `--nvfp4-w4a8-int` adds 9 to 10% to the decode rate and 4 to 6% to the time to
the first token, for +0.027% perplexity ([above](#numerical-checks)); on the RTX 5090 it is slower
than the default in both. For the Tesla P40, see the [document](#document-summaries) and
[server](#parallel-requests) tables.

`--embedding-residency host` leaves the token table's 722 MiB to the KV cache and the drafter: the
GPU holds 13.9 GiB of weights instead of 14.6 GiB and has 0.7 GiB more free after startup. The text
is the same, and on an RTX 5090 and an RTX 3090 every rate stays within 0.6% of the device table's.

### NVFP4 projections

The W4A16 products take their kernel from the number of tokens, and the matrix's K (4,096, 6,656 or
19,968) is known to the kernel. Every schedule of a width keeps that width's order of FP32 sums, so
the choice between them never changes the output.

| Tokens | Kernel |
|---|---|
| 1 | a GEMV |
| 2 | a two-token SIMT kernel |
| 3–16 | a tensor-core kernel with the K dimension divided among the warps and two tiles of 16 output rows a block, which share each step's activations |
| 17–64 | the same with two row tiles and 24, 32, 40, 48, 56 or 64 columns a block, or one tile |
| 65 and more | prompt kernels with one or two staged activation tiles |

Ampere and Ada cards widen each pair of weights with its scale in BF16, where the product is exact.
The card's [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)
chooses among the schedules of 17–64 tokens (`nvfp4_general_mid`) and of prompts
(`nvfp4_general_prefill`).

#### Batched NVFP4 projections

Aggregate decode tok/s of the executor alone, without prefill, sampling or HTTP: F16 KV, CUDA
Graphs, 64 slots of 1,024 tokens with a 128-token prefix each, medians of three groups of 16 steps
(Linux, CUDA 13.4.92).

| Active slots | RTX 3090, 350 W | RTX 4090, 450 W | RTX 5090, 575 W |
|---:|---:|---:|---:|
| 17 | 415 | 448 | 1,506 |
| 24 | 546 | 607 | 2,054 |
| 32 | 644 | 760 | 2,526 |
| 33 | 512 | 544 | 2,493 |
| 40 | 598 | 651 | 2,959 |
| 48 | 682 | 763 | 3,360 |
| 56 | 640 | 685 | 3,693 |
| 64 | 715 | 776 | 3,995 |

From 33 rows on, two warps divide K instead of four, so the logits of the same request can differ
between 32 and 33 active slots.

### Fast prefill

`--fast-prefill` on an Ada card (`sm_89`) runs a prompt pass's NVFP4 block matrices on the int8
tensor cores, as `--nvfp4-w4a8-int` runs every pass, and leaves decode, verification and the head
on their routes: an RTX 4090 reached the first token of the 64,000-token document in 22.7 s
instead of 28.9 s (table above), with 44 MiB more workspace. A pass of 64 rows or fewer, such as
the span that closes the reasoning or a short turn, keeps the default routes, which are faster
there. Over 63,260 tokens of WikiText the
mean NLL went from 1.795575 to 1.795883 (+0.017%). Other cards keep their routes: on an RTX 3090
the int8 prompt passes took 52.7 s against the default's 49.6 s, and
Blackwell's W4A4 MLPs are faster than both ([quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)).

### GSQ-RCO IQ3_XXS

ISTA-DASLab's build stores the text model in 3.00 bits a weight on average: twelve ggml formats
from IQ1_S to Q4_K chosen matrix by matrix, Q8_0 for every key and value matrix and an IQ4_XS head. The artifact keeps
those blocks and the BF16 token table, and adds Meta's vision tower and DFlash2 drafter.

**Memory.** The text model takes 9.24 GiB of the GPU and the drafter 1.7 GiB. The 2.5 GiB token
table stays in mapped host memory, from which a step reads one 13 KiB row a token: `--embedding-residency auto`
selects this for a BF16 table on Linux where the host has the memory. Under Windows and WSL2 the automatic
choice keeps the table on the GPU, and `--embedding-residency host` moves it. The configuration below sets
`host` itself. Windows may still count mapped host memory against the card, and no Windows run was made with this
artifact, so a 16 GB card is shown to suffice only under Linux. On an RTX 4090 the table
on the GPU gave the same tokens and the same speed at 4,096 tokens (193.4 and 193.2 tok/s with
drafts). `configs/muse-glimmer-iq3_xxs.ini` serves 131,072 tokens with images and drafts.
On an RTX 4080 SUPER with 16 GB it took 15.0 GiB, with the
vision tower's blocks streamed from 1.5 GiB of pinned host memory, answered a question about an image, and read a
109,997-token document in 59.7 s (1,840 tok/s).

**Speed.** Each row is one greedy `ninfer` request with a document of the given length and 128 new
tokens. The context is 65,536 tokens with an F16 cache, and 1,048,576 for the million-token document
with the cache format the row names. Everything but the token table is on the GPU. Every card ran
at its default power limit. The first token and the prompt rate are from the request without drafts.
The builds are of 22 December 2026, CUDA 12.9 on the V100 and P40 and CUDA 13.4 on the other cards.

| Card | Cache | Input tokens | First token | Prompt tok/s | Decode tok/s | Four drafts, tok/s |
|---|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Server, 600 W | F16 | 4,097 | 0.95 s | 4,320 | 119.2 | 243.4 |
|  | F16 | 64,000 | 14.9 s | 4,300 | 109.3 | 214.7 |
|  | F16 | 1,000,065 | 9 min 40 s | 1,730 | 49.0 | 50.2 |
| RTX 5090, 600 W | F16 | 4,097 | 0.95 s | 4,320 | 134.3 | 273.6 |
|  | F16 | 64,000 | 16.0 s | 4,010 | 123.2 | 241.9 |
|  | F16 | 1,000,065 | 11 min 59 s | 1,390 | 54.1 | 42.9 |
| RTX 4090, 450 W | F16 | 4,097 | 1.3 s | 3,230 | 91.2 | 193.1 |
|  | F16 | 64,000 | 20.8 s | 3,070 | 85.7 | 172.3 |
|  | `int8` | 1,000,065 | 14 min 30 s | 1,150 | 42.0 | 31.1 |
| A100 PCIe 80 GB, 300 W | F16 | 4,097 | 3.4 s | 1,200 | 78.5 | 121.5 |
|  | F16 | 64,000 | 55.0 s | 1,160 | 69.9 | 102.9 |
|  | F16 | 1,000,065 | 29 min 6 s | 572.9 | 27.6 | — |
| RTX 4080 SUPER 16 GB, 320 W | F16 | 4,097 | 1.9 s | 2,200 | 68.8 | 139.8 |
|  | F16 | 64,000 | 32.0 s | 2,000 | 63.8 | 123.3 |
| RTX 3090, 350 W | F16 | 4,097 | 2.7 s | 1,530 | 71.4 | 112.1 |
|  | F16 | 64,000 | 46.1 s | 1,390 | 63.8 | 95.1 |
|  | `int8` | 1,000,065 | 32 min 23 s | 514.8 | 22.6 | 14.7 |
| Tesla V100 SXM2 32 GB, 300 W | F16 | 4,097 | 4.6 s | 885.6 | 55.6 | 75.5 |
|  | F16 | 64,000 | 1 min 20 s | 801.5 | 51.0 | 69.3 |
|  | F16 | 1,000,065 | 1 h 22 min | 202.1 | 20.5 | — |
| Tesla P40, 250 W | F16 | 4,097 | 16.6 s | 246.6 | 8.8 | 12.6 |
|  | F16 | 64,000 | 5 min 56 s | 180.0 | 8.4 | 13.3 |
|  | `int8` | 1,000,065 | 8 h 18 min | 33.5 | 4.5 | — |

A dash marks a run that was not made or not completed. A million-token prompt reads slower than a short one because the 13 full-attention blocks score
every earlier position. At that length a verification of several rows costs far more than a single
step: drafts gained 2% on the PRO 6000, and lost 21% on the RTX 5090, 26% on the
RTX 4090 and 35% on the RTX 3090. `--spec none` turns them off. The million
tokens take 13.1 GiB of cache in F16 and 6.8 GiB in `int8`. With the weights and workspace that was 27.0
and 21.7 GiB of the GPU without drafts, 28.8 and 21.1 GiB with them: on 24 GB the Engine halves the prompt
chunk to 1,024 tokens to make room for the drafter. The P40 ran in 1,024-token chunks without drafts too,
in 19.4 GiB.

**Beside NVFP4.** On each card the same build and documents with the
[NVFP4 artifact](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all), at 7 drafts (4 on the V100):

| Card | Input tokens | First token, IQ3_XXS | NVFP4 | Decode, IQ3_XXS | NVFP4 | With drafts, IQ3_XXS | NVFP4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 Server, 600 W | 4,097 | 0.95 s | 0.38 s | 119.2 | 104.9 | 243.4 | 239.5 |
| RTX PRO 6000 Server, 600 W | 64,000 | 14.9 s | 6.9 s | 109.3 | 97.1 | 214.7 | 252.2 |
| RTX 5090, 600 W | 4,097 | 0.95 s | 0.42 s | 134.3 | 117.2 | 273.6 | 280.7 |
| RTX 5090, 600 W | 64,000 | 16.0 s | 8.1 s | 123.2 | 108.8 | 241.9 | 265.7 |
| RTX 4090, 450 W | 4,097 | 1.3 s | 1.7 s | 91.2 | 68.1 | 193.1 | 173.4 |
| RTX 4090, 450 W | 64,000 | 20.8 s | 28.6 s | 85.7 | 64.9 | 172.3 | 185.3 |
| A100 PCIe 80 GB, 300 W | 4,097 | 3.4 s | 2.4 s | 78.5 | 59.1 | 121.5 | 130.1 |
| A100 PCIe 80 GB, 300 W | 64,000 | 55.0 s | 39.7 s | 69.9 | 54.3 | 102.9 | 126.7 |
| RTX 3090, 350 W | 4,097 | 2.7 s | 3.6 s | 71.4 | 57.3 | 112.1 | 127.5 |
| RTX 3090, 350 W | 64,000 | 46.1 s | 1 min 2 s | 63.8 | 51.8 | 95.1 | 118.8 |
| Tesla V100 SXM2 32 GB, 300 W | 4,097 | 4.6 s | 3.9 s | 55.6 | 20.5 | 75.5 | 49.3 |
| Tesla V100 SXM2 32 GB, 300 W | 64,000 | 1 min 20 s | 1 min 11 s | 51.0 | 20.0 | 69.3 | 56.4 |

Without drafts the IQ3_XXS blocks decode 13–34% faster, and 2.6–2.7 times as fast on the V100. With drafts they
are 23–53% faster there and from 11% faster to 20% slower on the other cards. They
read a prompt 34–37% faster on the RTX 4090 and RTX 3090, at about 70% of the NVFP4 rate on the A100, at 85–89% on
the V100 and at about half or less on the Blackwell cards, whose tensor cores multiply NVFP4 directly. On the P40 the NVFP4 artifact
is the faster one for replies, 22.0 and 19.6 tok/s with 7 drafts in the [document summaries](#document-summaries) against 12.6 and
13.3 here with 4 (releases of 19 and 22 December), and the IQ3_XXS blocks read the prompt about twice as fast. On the WikiText passage below the NVFP4 artifact's mean NLL is 1.7407, against 1.9545.

**Draft width.** 256 greedy tokens with the lookup of 8 beside the drafter, tok/s:

| Card | Request | 2 | 3 | 4 | 5 | 7 |
|---|---|---:|---:|---:|---:|---:|
| RTX 5090, 600 W | 4,097-token document | 254.7 | 308.7 | 281.1 | 278.9 | 267.6 |
| RTX 5090, 600 W | story | 203.1 | 216.8 | 214.1 | 208.9 | 190.1 |
| RTX 5090, 600 W | C++ queue | 226.3 | 250.4 | 258.7 | 248.0 | 241.0 |
| RTX 4090, 450 W | 4,097-token document | — | 207.8 | 216.1 | 203.0 | 215.5 |
| RTX 4090, 450 W | story | — | 147.5 | 148.4 | 143.1 | 140.9 |
| RTX 4090, 450 W | C++ queue | — | 174.4 | 190.1 | 182.3 | 191.5 |
| RTX 4080 SUPER 16 GB, 320 W | 4,097-token document | — | — | 160.9 | — | 161.4 |
| RTX 4080 SUPER 16 GB, 320 W | story | — | — | 109.2 | — | 102.7 |
| RTX 4080 SUPER 16 GB, 320 W | C++ queue | — | — | 137.1 | — | 131.6 |
| RTX 3090, 350 W | 4,097-token document | 123.6 | 135.1 | 126.1 | 118.5 | 120.3 |
| RTX 3090, 350 W | story | 95.8 | 98.9 | 91.3 | 82.4 | 76.7 |
| RTX 3090, 350 W | C++ queue | 107.0 | 109.7 | 109.2 | 99.6 | 93.4 |
| Tesla V100 SXM2 32 GB, 300 W | 4,097-token document | — | 93.1 | 92.2 | — | 79.8 |
| Tesla V100 SXM2 32 GB, 300 W | story | — | 68.9 | 62.4 | — | 53.5 |
| Tesla V100 SXM2 32 GB, 300 W | C++ queue | — | 75.8 | 73.1 | — | 62.8 |
| Tesla P40, 250 W | 4,097-token document | 13.3 | 14.8 | 12.8 | — | 10.8 |
| Tesla P40, 250 W | story | 11.3 | 11.2 | 9.7 | — | 8.0 |
| Tesla P40, 250 W | C++ queue | 12.4 | 12.6 | 11.6 | — | 9.1 |

These widths ran on releases of 22 December 2026. A GGUF verification of up to eight rows costs more for each
added row than an NVFP4 one, and little more past them: 15 drafts gain on code and lose on prose. Without `--spec` a
lone request on Ampere and newer therefore adapts each round between 1 and 15 drafts (`--adaptive-mtp`) to
how far the drafts survive and what the rounds of each width cost. Before Ada it steps over 5 to 7 drafts, whose
six to eight rows take longer than nine; with `--adaptive-mtp` a `--draft-tokens` limit of 5 to 7 therefore acts
as 4 there. The measured costs carry over between requests: the median of the first three rounds of a new request rescales them
to its context length. The fixed widths before it (4 on the RTX 5090 and 4090, 3 on the
RTX 3090) and the adaptive one, greedy, low effort, tok/s:

| Card | C++ queue | Recurrence | Story | Explanation in Russian | 8,191-token summary |
|---|---:|---:|---:|---:|---:|
| RTX 5090, 575 W | 255.9, 279.4 | 324.4, 383.7 | 157.3, 162.6 | 144.5, 152.9 | 179.6, 185.6 |
| RTX 4090, 450 W | 187.4, 193.3 | 248.0, 322.1 | 125.0, 123.8 | 105.0, 106.3 | 141.5, 140.2 |
| RTX 3090, 350 W | 97.9, 105.0 | 124.8, 165.4 | 71.3, 70.0 | 62.2, 62.3 | 79.0, 79.3 |

Older cards take 3 drafts, where three were faster than four in all nine requests above, by 0.5–16%. The A100
follows the RTX 3090's rule and Turing the older cards' without a measurement of their own. The width follows
measured times, so where two tokens' logits nearly tie a greedy reply can differ between two runs; a fixed width
with `--no-draft-probes` repeats.
`--spec dflash2 --draft-tokens N --lookup-ngram 8` sets a fixed width.

**Numerical checks.** All 627 text tensors of the artifact were compared with the GGUF, rows in the
release's order: every byte is equal. An FP64 run of the stored weights
(`tools/reference/muse_glimmer.py --gguf`) gave a mean NLL of 1.9542 over the 2,309 scored
tokens of a WikiText passage, the engine 1.9545. The largest sum of 32 activations in those tokens
was 135, far below the FP16 limit of 65,504 that the products' block sums have. The engine test covers
drafts, context reuse, images, video and parallel sequences on this artifact.
`--tensor-parallel` with two ranks on one RTX 4090 gave one rank's text in a short answer. On two Tesla V100 cards that
exchanged data through host memory, decode without drafts rose from 55.6 to 68.3 tok/s after 4,097 tokens and from 51.0 to
63.5 after 64,000, and prompts read at about half of one card's speed (450 and 427 tok/s).

ISTA-DASLab [reports](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) for this GGUF in llama.cpp, at reasoning
effort `xhigh`, AIME25 98.96, GPQA-Diamond 90.40 and LiveCodeBench v6 91.62, against 100.00, 90.74 and 91.05
for the BF16 model. These benchmarks were not repeated in NInfer.

### GSQ-RCO IQ2_XS and IQ2_S

The two smaller builds of the same series put the text model on a 12 GB card. They differ from IQ3_XXS in the
formats alone: the same BF16 token table in host memory, vision tower and DFlash2 drafter, and the same
[conversion](#gguf-blocks) with the other file as `--source gguf=`.

| | IQ2_XS | IQ2_S | IQ3_XXS |
|---|---:|---:|---:|
| Text weights, bits a weight on average | 2.50 | 2.75 | 3.00 |
| Text weights on the GPU | 7.72 GiB | 8.48 GiB | 9.24 GiB |
| [Artifact](https://iamwavecut.github.io/ninfer-all/docs/models.html#muse-glimmer-15) | 13.61 GiB | 14.37 GiB | 15.13 GiB |
| Mean NLL of 2,013 text tokens, lower is better | 2.1163 | 1.9457 | 1.9242 |
| AIME25 | 97.50 | 98.96 | 98.96 |
| GPQA-Diamond | 86.87 | 87.21 | 90.40 |
| LiveCodeBench v6 | 85.90 | 90.29 | 91.62 |

The mean NLL is the engine's on an RTX 4090. The last three rows are
[ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), of the GGUFs in llama.cpp at reasoning
effort `xhigh`, and were not repeated in NInfer. IQ2_XS loses the most, in plain text and in code: take IQ2_S where it fits.

**On a 12 GB card.** An RTX 3060 at 170 W under Linux, without a display, `--embedding-residency host`. Greedy requests through
`ninfer-serve` with 256 new tokens, two a cell, the slower decode shown, release 2026-12-23.1:

| Build | Context | Drafts | GPU memory | Input tokens | First token | Prompt tok/s | Decode tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| IQ2_XS | 65,536 | default | 11.4 GiB | 4,066 | 7.0 s | 581 | 42.9 |
|  |  |  |  | 63,987 | 2 min 0 s | 533 | 28.3 |
| IQ2_XS | 65,536 | none | 10.0 GiB | 4,066 | 7.0 s | 584 | 30.1 |
|  |  |  |  | 63,987 | 1 min 59 s | 536 | 25.8 |
| IQ2_S | 32,768 | default | 11.5 GiB | 4,066 | 6.9 s | 586 | 42.1 |
| IQ2_S | 65,536 | none | 10.8 GiB | 4,066 | 6.8 s | 597 | 28.7 |
|  |  |  |  | 63,987 | 1 min 57 s | 547 | 27.3 |

At 65,536 tokens the drafter does not fit beside IQ2_S, with an `int8` cache either; without `--spec` the Engine then
runs without drafts and says so in its log. With `--vision` at 32,768 tokens neither build has room for the
drafter: 11.2 GiB for IQ2_XS and 10.5 GiB for IQ2_S, and each answered a question about an image. A card that also drives a
desktop has less memory than these runs had. Windows was not tried. `configs/muse-glimmer-iq2_xs.ini`
serves 65,536 tokens and `configs/muse-glimmer-iq2_s.ini` 32,768, both with drafts and without images.

**On an RTX 4090** at 450 W, the same requests and release with a 65,536-token context:

| Build | GPU memory, drafts and none | Input tokens | First token | Prompt tok/s | Decode tok/s | Default drafts, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_XS | 12.2 and 10.3 GiB | 4,066 | 1.2 s | 3,283 | 87.2 | 178.2 |
|  |  | 63,994 | 20.7 s | 3,088 | 81.1 | 119.7 |
| IQ2_S | 12.9 and 11.1 GiB | 4,066 | 1.2 s | 3,340 | 81.0 | 173.8 |
|  |  | 63,994 | 20.2 s | 3,165 | 83.6 | 139.3 |
| IQ3_XXS | 13.7 and 11.8 GiB | 4,066 | 1.2 s | 3,381 | 75.3 | 139.6 |
|  |  | 63,994 | 19.9 s | 3,215 | 70.8 | 108.8 |

Without drafts IQ2_XS decodes 15–16% faster than IQ3_XXS and IQ2_S 8–18%, with drafts 10–28% and 24–28%. Prompts
read 1–4% slower.

**Numerical checks.** All 627 text tensors of each artifact are the GGUF's, byte for byte, rows in the release's order. On the
2,013 tokens of the first table an FP64 run of the stored weights gave a mean NLL of 2.1125 for IQ2_XS and
1.9446 for IQ2_S. The engine gave 2.1163 and 1.9457 on the RTX 4090, and 2.1120 and 1.9506 on the RTX 3060: up to 0.006
from it. IQ3_XXS came within 0.0003 on another passage.

## Convert

Download Meta's NVFP4 release and its DFlash2 assistant; for the Uncensored artifact also
OpenUncensored's `abliteration_edit.safetensors`.

```bash
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \
  --device cpu --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --components text,vision,dflash2 --name 'Muse Glimmer 1.5 30B NVFP4' \
  --out Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \
  --device cpu --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --source ablation=abliteration_edit.safetensors \
  --components text,vision,dflash2,ablation --name 'Muse Glimmer 1.5 30B Uncensored NVFP4' \
  --out Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
```

The recipe keeps every NVFP4 matrix's E2M1 codes and E4M3 block scales as stored, with one FP32
divisor per matrix and, for the MLPs, the divisor of their calibrated input scale. The vision
tower's MXFP8 matrices keep their codes and E8M0 scales. The token table and the head gain 64 zero
rows, to 202,112. The centered norms' gains become FP32 (1 + w). The drafter's NVFP4 matrices keep
their words; its convolution and selector stay BF16.

### Packed INT4

Use Meta's [INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
and its [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).
The recipe supports text and DFlash2. The INT4 release uses a different set of formats for its
vision encoder. For images or video, use the NVFP4 recipe above.

```bash
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-INT4 --recipe muse_glimmer_int4 \
  --source dflash2=Muse-Glimmer-1.5-30B-INT4-assistant --device cpu \
  --components text,dflash2 --out Muse-Glimmer-1.5-30B-INT4-ninferall-v4.ninfer
```

For the target alone, omit `--source` and use `--components text`. Do not mix the two releases.
Both INT4 models keep the trained [fractional Q4](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#38-fractional-q4)
weights. Each group of 256 weights takes 132 bytes, its code bytes ordered for the tensor cores
except in the token table. The engine reads the packed groups directly,
including the embedding and output head. It expands the codes to BF16 in registers and accumulates
in FP32. It uses BF16 tensor cores for multiple rows on Ampere and newer GPUs, and a warp per dot
product for one row or on earlier GPUs. NVFP4 activation options do not change these matrices.
Different checkpoints can produce different tokens.

On an RTX 4090 (450 W, Linux, CUDA 13.4) one greedy request with a 4,097-token document, 128 new
tokens, low effort, INT8 KV and an 8,192-token context reaches its first token in 3.63 s and
decodes at 77.8 tok/s with 7 drafts, and in 3.72 s and at 57.3 tok/s with 15. The NVFP4 model takes
1.98 s and 111.7 tok/s, and 2.04 s and 109.0 tok/s. The matrix kernels stay within 5.48 × 10⁻⁶
relative RMS of FP64 dots over the reconstructed weights (`ninfer_muse_kernels_test`).

### GGUF blocks

`muse_glimmer_gguf` takes the text model's matrices from a llama.cpp `muse-glimmer` GGUF, block for
block, and the other components from Meta's NVFP4 releases. `--model` names Meta's NVFP4 directory:
its config, tokenizer and chat template, and the shard of its vision tower
(`model-00005-of-00005.safetensors`); its text shards are not read.

```bash
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --local-dir .
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --exclude 'model-0000[1-4]-of-*' --local-dir Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir Muse-Glimmer-1.5-30B-NVFP4-assistant
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_gguf --device cpu \
  --source gguf=Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --source dflash2=Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --components text,vision,dflash2 --name Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS \
  --out Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer
```

llama.cpp's exporter interleaves the halves of each head's query and key rows for its rotation; the
recipe moves those whole rows back to the release's order, which changes no block. The four centered
norms of a layer are FP32 gains 1 + w in the GGUF already. The head and the BF16 token table gain 64
zero rows. The recipe checks the GGUF's metadata against the release's config and refuses a GGUF
with learned query or key norms, a token table in a block format, or tensors it would leave out.

### BF16 checkpoints

`muse_glimmer_nvfp4_bf16` quantises a BF16 checkpoint of the release's geometry, such as a fine-tune
without an NVFP4 release, to the formats of the NVFP4 artifact. The example takes
[Muse Glimmer 1.5 30B Unbound](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound):

```bash
hf download nokeepai/Muse-Glimmer-1.5-30B-Unbound --local-dir Muse-Glimmer-1.5-30B-Unbound
hf download nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --local-dir .
python3.11 -m tools.convert --model Muse-Glimmer-1.5-30B-Unbound --recipe muse_glimmer_nvfp4_bf16 \
  --device cpu --source dflash2=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --components text,vision,dflash2 --name 'Muse Glimmer 1.5 30B Unbound NVFP4' \
  --out Muse-Glimmer-1.5-30B-Unbound-NVFP4-ninferall-v4.ninfer
```

The text matrices, the token table, the head and the vision tower's first MLP matrices become NVFP4:
one FP32 divisor a matrix that brings its largest weight to 2,688, the largest NVFP4 value, one E4M3
scale per 16 weights from their largest magnitude, and the nearest E2M1 code. The tower's attention
and second MLP matrices become MXFP8, one power of two per 32 weights. The rounding uses the weights
alone, without the calibration of Meta's release. The artifact holds no input scales, so its MLPs
run with BF16 activations on Blackwell too, or in INT8 with `--nvfp4-w4a8-int`.

The Unbound artifact takes 20,477,917,440 bytes (19.07 GiB) with the drafter in Q8_0. On an RTX 4090
it answered text, image and tool-call requests; DFlash2 had 50 % of its drafts accepted on a coding
request and 40 % on an image description. Its perplexity has not been compared with the BF16
checkpoint's.

With every recipe but `muse_glimmer_int4`, `--source dflash2=` also takes a llama.cpp `dflash` GGUF
of the drafter: its block matrices stay as stored, and its norms, convolution bases and codebooks
become BF16.

## Uncensored

To switch the edit on or off per request, download the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-NInfer-all)
and [load it with `--lora`](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer)
on the base NVFP4 or INT4 model or a compatible fine-tune. The Uncensored artifact below always applies its edit.

[OpenUncensored's edit](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) is a
directional ablation (abliteration): for each layer's attention and MLP a unit vector v and a
strength s. Its release applies them at run time to the BF16 model. The Uncensored artifact stores
them as its `ablation` component beside Meta's NVFP4 weights, and the engine computes
o − s v (v · o) of each sublayer's output o before its post norm, in FP32.

After the 4,097-token document the Uncensored artifact
decodes at 55.6 tok/s without drafts and 81.8 with 4 drafts and lookup on the RTX 3090 (55.8 and
83.3 for the base). Its mean NLL is within 0.0016 of the FP64 reference with the same edit
([above](#numerical-checks)).
