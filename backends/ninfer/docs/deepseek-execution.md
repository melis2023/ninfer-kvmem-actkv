# DeepSeek execution

Inspect prompt processing and the DSpark drafter.

[Return to DeepSeek-V4.1-Flash](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html)

## IQ1_M experts in prompt chunks

Prompt chunks run the routed experts on ggml's integer tensor-core matrix kernel (decode and
verification calls of 9 to 64 tokens where the route table has it faster, [GGUF
products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)), the IQ1_M banks (12 in the IQ1_M build, 44 in the Coder build) once a
call routes enough rows to each expert: 6 on average for their down products and more than 16 for
their gate and up products, from 384 and 1,025 tokens with 384 experts a block and from 192 and 513
with the Coder build's 192 (a 2048-token chunk routes 32 or 64). Below that they run on the vector
kernel in groups of eight columns: the matrix kernel would leave most of its tile columns empty and
gather a row for every pair, where the vector kernel reads each token's row once for all of its
experts. Up to 16 rows an expert its column tiles are 16 wide, and in prompt steps on an RTX 4090 it
ran gate and up products there at 0.89 to 1.02 times the vector kernel's speed ([IQ1_M routes per
card](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#iq1_m-routes-per-card)). Causal scoring (`ninfer-perplexity`) runs 256-token steps: 8 rows an
expert with the Coder build's 192 experts, whose down products take the matrix kernel and gate and
up products the vector kernel, and 4 with 384 experts, all on the vector kernel. llama.cpp
multiplies IQ1_M on its vector kernels only; NInfer's tile loader unpacks each row of eight grid
values g, shifted by ±1/8, into the int8 values 8g ± 1 and each 16 values' scale into d (2s + 1) /
8, the integers and scales of its own vector kernel. `--iq1m-experts vector` keeps every IQ1_M call
on the vector kernel. The two routes keep the activation's scale per 32 values in FP32 (matrix) or
binary16 (vector) and sum in different orders, so their outputs differ slightly;
`ninfer_linear_gguf_moe_iq1m_test` holds both against FP64 products at the experts' shapes. On the
Tesla V100 the IQ1_M banks stay on the vector kernel.

## Prompt spans

A prompt runs in chunks of 2048 tokens unless `--prefill-chunk` asks for another multiple of 128
(at most 4096); a card without room for a chunk's workspace takes the widest of 2048, 1024 and 512
below it that fits, and the startup log says so. A 2048-token chunk routes to nearly every expert
of every block, so a prompt run chunk by chunk copies nearly all the experts the cache lacks once
per chunk: about 100 GiB a chunk with host experts. With host or disk experts the executor runs a
prompt's chunks block by block instead:

- **One sweep per span.** Every chunk of a span passes a block before any passes the next, so the
  block's bank is filled once for all of them, and the delivery fills the next block's bank while
  the chunks compute. A chunk's arithmetic is the same as chunk by chunk, so the outputs are the
  same ([below](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#numerical-checks)).
- **Span length.** Eight chunks (16,384 tokens), four or two, within `--max-context`: the longest
  whose buffers fit in the memory the expert cache would get and take no more than an eighth of
  that memory and the two banks together. The startup log names it (`prompt chunks of 2048 tokens
  block by block in spans of 16384 tokens`); a card without room for two chunks runs chunk by
  chunk.
- **Memory.** A span keeps its residual streams, coefficients and index selections between blocks:
  1,323 MiB for 16,384 tokens. Beside the default elastic expert cache, the span borrows them from
  the cache while it runs and gives them back after it, so decode keeps the whole cache; a span
  the cache cannot lend them to at that moment runs as two halves of whole chunks, each a span the
  cache may lend to, down to chunk by chunk. With a fixed
  `--expert-cache-mib` they stay in the workspace. The Engram rows of a span's tokens are staged
  on the card (about 95 MiB more than for one chunk).
- **Several GPUs.** With `--tensor-parallel` the span's buffers stay on the first device, which
  also sizes the span, and each MoE call still takes one chunk: every device's delivery fills its
  bank of a block once for all of the span's chunks. Measured on two RTX 3090s without peer
  access (2026-11-04, IQ1_M with host experts, one run each): a 9,672-token prompt prefilled at
  670.9 tok/s against 451.4 chunk by chunk (one RTX 3090 with spans: 576.5), with the same
  tokens; decode did not change (30.3 tok/s after that prompt, 41.4-41.7 on a short one).

## The prefill tail

Blocks 21 to 39 come after block 20, the last block that keeps compressed caches. Each attends over
block 20's caches and its own window of 128 positions and keeps nothing else, so the state those
blocks leave at a position, and the logits there, depend only on their rows within 19 × 127 + 1 =
2,414 positions before it. `--prefill-tail` chooses the prompt rows they run:

- **`exact`** (the default). A prompt step runs blocks 21 to 39 from the row 2,414 positions
  before the state its run of steps keeps (the prompt's end, the checkpoint where the last user
  turn closes, a shared prefix), starting at the prompt chunk that holds that row; a step that
  ends before that chunk leaves them out. Each chunk runs whole or not at all, the rows a step runs
  read none it left out, and the products keep the shapes of a full run, so tokens, log
  probabilities and kept states are `full`'s bit for bit.
- **`full`** runs every row through every block.
- **`N`** (at least 128, the window) runs the last `N` rows before each kept state, from that row
  rather than from its chunk: a lossy mode. Its products take other shapes, so they round
  differently from `full`'s, and below 2,414 the kept states and logits also lose rows they depend
  on.
- **A stopped prompt.** A request stopped inside its prompt leaves those blocks behind the rest of
  the sequence's state. NInfer keeps no image of that state; the next prompt on the sequence starts
  from its last checkpoint, from the host store or from the beginning.
- **The last block.** A prompt chunk that produces no logits runs block 39 only up to its window
  latents: its attention output and experts feed only the head. The latents are those of the whole
  block, so tokens, log probabilities and kept states keep their bits under every tail.
- **Scoring.** Causal scoring computes every position's logits, so it runs every row. A chunk before
  the first scored position runs block 39 only up to its window latents, unless an `N` tail shorter
  than the chunk would then leave rows out.

Prefill rates, the outputs and the cost of a stopped prompt are
[measured below](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#prefill-tail-iq1_m-experts-and-engram-reads).

## The DSpark drafter

DeepSeek-V4.1-Flash-1017 ships DSpark, a drafter of three blocks of the backbone's shape. Two
quantizations of it convert to the artifact's `dspark` component: Unsloth's
`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, in Q8_0 with MXFP4 routed experts, whose blocks the
converter stores as they are, and the drafter of beamster's Sushi STQ pack
([the STQ drafter](#the-stq-drafter)). With `--spec dspark` the executor loads either beside the
model:

- **What it reads.** At every position the backbone computes, the mean of the four streams entering
  blocks 37, 38 and 39, projected (`fc`) and normalized into a key and value latent of each drafter
  block, written to that block's window ring: the prompt's last 128 rows, every decode row and the
  rows a verification keeps.
- **A round.** The drafter runs the last accepted token and four noise tokens through its three
  blocks in one pass (each row attends over the ring and over all five rows; the MoE routes each
  row to 3 of 128 experts beside a shared expert), adds a rank-256 Markov term of the previous token
  to the backbone's head logits and takes each row's greedy token (with `--gumbel-sampling`, a
  sampled request's draw under the target's keyed noise,
  [coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)), so five rows give five drafts.
  A confidence head scores each draft; the round keeps the drafts up to the first scored below
  `--draft-confidence` (0.5 by default, Strata's for this drafter; 0 keeps every draft), at most
  `--draft-tokens`, and with none decodes one token.
- **Exactness.** The target verifies the drafts in one pass of decode rows. Its attention splits a
  row's keys the same way however many rows a pass has, and the log probabilities split a row's
  vocabulary the same way however many rows they reduce, so a verified token and its log
  probability are bit for bit those of plain decoding: greedy runs with and without the drafter
  gave the same tokens and log probabilities with host and disk experts on an RTX 4090 and with
  host experts on an RTX PRO 6000. A sampled request keeps a draft only while it equals the
  target's own draw, as context-lookup drafts are kept.
- **One request.** The drafter drafts while one request decodes; with more, each round decodes one
  token per request.
- **Memory.** Unsloth's drafter's weights take 7.3 GiB of device memory, almost all of it its 384
  MXFP4 experts, and the STQ drafter's 3.52 GiB, or 1.94 GiB with the 64 experts a block it keeps
  on the card by default ([the drafter's experts](#the-drafters-experts)); its Markov embedding
  (63 MiB), of which a step reads one row, stays in pinned host memory. The rings take 0.39 MiB per
  sequence (twice that with prefix checkpoints) and the tapped streams 7.5 MiB. The expert cache
  gives up that memory: on an RTX 4090 with host experts it keeps 73 experts with Unsloth's drafter
  and 618 with the STQ drafter instead of 1,137, and with Unsloth's drafter prompt spans shorten to
  8,192 tokens. The Markov embedding in host memory leaves the cache 8 more slots: 913 instead of
  905 on an RTX 3090 with disk experts and the STQ drafter.

On October 26, 2026, two rented hosts ran Unsloth's drafter on the prompts of the
[Strata comparison](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#against-strata-on-one-host) (one request, greedy, thinking off, host experts):
that comparison's RTX 4090 host, with and without [the CPU share](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#the-cpu-share), and an RTX PRO
6000 (600 W, PCIe 5.0 x16) with a 24-core Threadripper PRO 7965WX and 188 GiB of RAM, NVIDIA driver
595.99, with the build before the CPU share, which copied every miss as `--expert-dma-share 1` does
(the CPU share was not run there):

| card | drafts | decode, short answer | decode after 8,086 tokens | prefill of 8,086 tokens | drafts accepted, short and long |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | none | 50.8 tok/s | 48.3 tok/s | 1,210 tok/s | |
| | `--spec dspark` | 83.1 tok/s | 75.0 tok/s | 1,290 tok/s | 38 of 58, 16 of 26 |
| | `--spec dspark --draft-tokens 3` | 83.3 tok/s | 77.0 tok/s | 1,290 tok/s | 37 of 53, 16 of 24 |
| RTX 4090, CPU share | none | 38.9 tok/s | 31.4 tok/s | 938 tok/s | |
| | `--spec dspark` | 39.9 tok/s | 33.2 tok/s | 693 tok/s | 43 of 68, 16 of 31 |
| RTX 4090, `--expert-dma-share 1` | none | 33.5 tok/s | 26.6 tok/s | 929 tok/s | |
| | `--spec dspark` | 25.1 tok/s | 20.2 tok/s | 688 tok/s | 43 of 68, 16 of 31 |

- **A card that caches most experts gains.** With the drafter the RTX PRO 6000 keeps 10,317 of the
  15,360 experts on the card (11,387 without) and decodes 1.6 times as fast after the short prompt
  and 1.55 times after the long one; three drafts a round decode as fast as five.
- **A 24 GB card gains with the CPU share.** With the drafter the RTX 4090 keeps 73 experts on the
  card (1,137 without), so nearly every expert a round's rows route to is missing. With the CPU
  share the drafter decodes 1.03 and 1.06 times as fast as plain decoding; copying every miss it
  decodes 25% and 24% slower. Either way prefill slows by 26%, in spans of 8,192 tokens
  ([why](#the-stq-drafter)). On the
  same host Strata's `--dspark on` decodes at 34.3 and 38.7 tok/s
  ([above](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#against-strata-on-one-host)).
- **Strata on the RTX PRO 6000.** Strata 0.2.6 exited with `router picked expert 2147483647` in
  each of its ten runs on that host: the flags its app starts the engine with, `--dspark on` and
  `--dspark on --dspark-block 3`, each on both prompts; the app's flags with `--reserve-mib 4096`
  and `16384`, which left 4 and 16 GiB of the card free; `--dspark off`; and `--dspark off
  --vram-experts 0.5`. That host has no Strata numbers.
- **Memory.** On the RTX PRO 6000 the server peaked at 116.2 GiB of resident host memory with the
  drafter and 116.0 GiB without it.

One run per row; no spread is measured.

Without `--spec` the drafter drafts while one request decodes (`--max-concurrency 1`) on a Volta
or newer card, with device experts or with host experts that the CPU shares; with host experts a
round keeps its drafts up to the first scored below 0.7 (`--draft-confidence 0.7`). Disk experts,
`--expert-dma-share 1` and `--lookup-ngram` decode without it. On December 18, 2026 one RTX 3090
at its stock 350 W served the 1017 Coder GSQ-RCO IQ2_XXS artifact without its Engram table
(`--no-ngram-table`), one request, 512 tokens each of four prompts with thinking off, greedy and at
the release's sampling (seed 7); tok/s:

| experts | drafts | greedy: code / prose / math / edit | sampled: code / prose / math / edit |
|---|---|---|---|
| host | none | 36.2 / 36.1 / 44.6 / 35.9 | 34.8 / 37.1 / 39.0 / 35.6 |
| | `--spec dspark` | 42.3 / 38.0 / 51.8 / 47.9 | 32.2 / 35.6 / 43.4 / 43.7 |
| | `--spec dspark --draft-tokens 3` | 42.1 / 39.1 / 54.2 / 46.4 | 31.4 / 35.1 / 42.4 / 42.6 |
| | `--spec dspark --draft-confidence 0.7` | 42.7 / 37.3 / 53.2 / 47.3 | 34.1 / 35.4 / 47.5 / 46.3 |
| | `--lookup-ngram 8` | 35.6 / 43.3 / 52.8 / 41.8 | 34.7 / 37.1 / 40.0 / 41.5 |
| disk | none | 17.0 / 19.8 / 29.9 / 20.5 | 19.6 / 22.1 / 24.5 / 20.8 |
| | `--spec dspark` | 18.5 / 16.7 / 24.5 / 19.6 | 15.1 / 17.5 / 19.6 / 18.4 |

The confidence 0.7 was not measured on a card whose cache holds most experts, nor with device
experts, which keep the drafter's 0.5.

A [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter trained for this model can draft instead:
`--spec dspine --draft-model PATH --draft-tokens N` (1 to 7) loads it beside a model without
`--spec dspark`, and `--draft-min-p P` verifies through the first draft whose confidence is at or
below P. Its rounds verify as DSpark's do, for up to eight requests at once. If it taps a block
after the last KV source block, the [prefill tail](#the-prefill-tail) is off. No DSpine drafter for
DeepSeek-V4.1 is published yet.

### The STQ drafter

beamster's `DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw` pack, made for sushi (an engine for Apple
Silicon), stores the release's drafter (`mtp.0..2`) in STQ, a trellis code. A matrix's weights
are 16 × 16 tiles, each a bitstream of 16-bit words read as overlapping codewords: 64 words a tile
in the trunk (SPEC1, 15-bit codewords, 4 bits a weight) and 32 in the routed experts (PAIR1, 16-bit
codewords, 2 bits a weight). A hash of a weight's codeword selects two FP16 halves whose sum, times
4,096, is the weight, and the matrix works between orthonormal 128-point Hadamard transforms with
FP16 sign vectors: y = s_out ⊙ H(Wᵀ H(s_in ⊙ x)). The converter stores the words and signs as the
pack does (`uint16` and `fp16` objects) and the drafter's vectors as the release's. The executor's
STQ product decodes each tile in registers and keeps the activations in FP32, for the 5 rows of a
draft and the ring's rows in tiles of 8; the grouped `wo_a` and the routed experts (3 of 128 a row,
all on the card) run as products over ids. The rest of a round, the rings, the Markov term and the
confidence head are those of Unsloth's drafter.

The two drafters quantize the same weights differently; their vectors, Markov tables and
confidence heads are equal. Decoded, the STQ trunk's matrices agree with Unsloth's Q8_0 ones at
cosines of 0.996 to 0.998, and the gate, up and down products of five sampled experts a block with
its MXFP4 ones at 0.91 to 0.97, except two of block 2's down products at 0.84 and 0.89.

On October 27, 2026, both drafters ran beside the same GSQ backbone (the artifacts' text objects
equal byte for byte) on two rented hosts: an RTX 4090 (450 W, PCIe 3.0 x16) with a 24-core EPYC
7352 and 251 GiB of RAM, NVIDIA driver 615.71.09, and an RTX PRO 6000 (500 W, PCIe 5.0 x16) with a
Core Ultra 9 285K and 249 GiB of RAM, driver 580.178.04. One request, greedy, host experts, the
CPU share on: the two prompts of the [Strata comparison](https://iamwavecut.github.io/ninfer-all/docs/deepseek-results.html#against-strata-on-one-host) (the short
answer, up to 128 tokens; 32 tokens after the 8,086-token prompt), a code request (384 tokens), a
reasoning request with thinking on (384 tokens) and a summary of the 8,086-token prompt (up to 256
tokens). Decode rates are the second run of each request, its prompt from the prefix cache;
prefill is the 8,086-token prompt's first run.

Decode and prefill, tok/s:

| card | drafter | `--draft-confidence` | experts on the card | short answer | after 8,086 tokens | code | reasoning | summary | prefill of 8,086 tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4090 | none | | 1,137 | 28.1 | 28.7 | 22.8 | 30.3 | 20.5 | 620 |
| | Unsloth's | 0.5 | 73 | 22.0 | 19.7 | 23.2 | 26.0 | 18.2 | 405 |
| | STQ | 0.5 | 618 | 25.9 | 24.3 | 27.1 | 36.6 | 20.9 | 634 |
| | Unsloth's | 0 | 73 | 14.6 | 11.8 | 20.1 | 23.6 | 11.7 | 405 |
| | STQ | 0 | 618 | 18.9 | 14.9 | 24.4 | 30.5 | 13.9 | 633 |
| RTX 4090, `--expert-cache-mib 500` | none | | 70 | 20.9 | 19.6 | 18.1 | 22.0 | 17.3 | 623 |
| | Unsloth's | 0.5 | 70 | 22.5 | 19.9 | 23.1 | 27.5 | 19.1 | 409 |
| | STQ | 0.5 | 70 | 23.4 | 21.4 | 24.3 | 29.5 | 18.7 | 624 |
| RTX PRO 6000 | none | | 11,387 | 84.2 | 79.6 | 81.4 | 82.4 | 79.4 | 1,250 |
| | Unsloth's | 0.5 | 10,316 | 114.3 | 107.0 | 170.0 | 143.0 | 123.2 | 1,250 |
| | STQ | 0.5 | 10,868 | 119.2 | 102.2 | 168.8 | 136.5 | 115.9 | 1,260 |
| | Unsloth's | 0 | 10,316 | 94.9 | 72.4 | 158.2 | 127.9 | 92.2 | 1,240 |
| | STQ | 0 | 10,868 | 97.6 | 70.9 | 157.5 | 124.3 | 96.0 | 1,260 |

Drafts over the five requests' first runs; tokens per target pass count verification passes and
the steps that decode one token:

| card | drafter | `--draft-confidence` | drafts accepted | accepted at positions 1 to 5 | tokens per target pass |
|---|---|---|---:|---:|---:|
| RTX 4090 | Unsloth's | 0.5 | 724 of 1,035 | 264, 183, 123, 94, 60 | 3.00 |
| | STQ | 0.5 | 728 of 987 | 265, 182, 127, 94, 60 | 3.03 |
| | Unsloth's | 0 | 761 of 1,635 | 258, 186, 136, 108, 73 | 3.34 |
| | STQ | 0 | 762 of 1,630 | 259, 189, 134, 106, 74 | 3.35 |
| RTX PRO 6000 | Unsloth's | 0.5 | 657 of 905 | 241, 155, 113, 82, 66 | 3.07 |
| | STQ | 0.5 | 655 of 889 | 236, 162, 110, 84, 63 | 3.05 |
| | Unsloth's | 0 | 688 of 1,440 | 231, 166, 124, 91, 76 | 3.40 |
| | STQ | 0 | 692 of 1,420 | 226, 170, 121, 96, 79 | 3.45 |

- **Acceptance is equal.** On each card the two drafters accept the same number of drafts within
  1%, with close counts at each position; at the 0.5 floor the STQ drafter proposes 2 to 5% fewer.
  Every arm gave plain decoding's tokens on its card (the two cards' answers differ from each
  other, so acceptance compares within a card).
- **On a 24 GB card the STQ drafter is the faster one.** With it the RTX 4090 keeps 618 experts on
  the card, with Unsloth's 73, and decodes 1.15 to 1.41 times as fast as with Unsloth's drafter.
  Against plain decoding it gains 19% on code and 21% on reasoning and 2% on the summary, and loses
  8% on the short answer and 15% after the long prompt; Unsloth's drafter gains only on code (2%).
  With both caches held at 500 MiB the STQ drafter decodes 1.04 to 1.08 times as fast as Unsloth's
  on four requests and 0.98 times on the summary, so most of its lead is the cache it leaves.
- **Prefill beside Unsloth's drafter.** It slows the RTX 4090's prefill from 620 to 405 tok/s; the
  STQ drafter's 634 tok/s matches plain prefill. A span borrows its buffers from the expert cache;
  beside Unsloth's drafter the 73-expert cache cannot lend a whole prompt's, the 8,086-token prompt
  runs in pieces and every layer's experts cross the bus twice. Nsight Systems counted 198 GiB of
  host-to-device copies during the request with Unsloth's drafter against 97 GiB with the STQ
  drafter, at the same kernel time (4.9 s). With the cache fixed at 500 MiB, Unsloth's spans shrink
  to 4,096 tokens and the prompt takes two (409 tok/s), while the other arms keep one span of
  16,384. The RTX PRO 6000 prefills at 1,240 to 1,260 tok/s in every arm.
- **A card that caches most experts.** On the RTX PRO 6000 both drafters decode 1.3 to 2.1 times
  as fast as plain decoding. The STQ drafter is 4% faster than Unsloth's on the short answer and 1
  to 6% slower on the other four requests; what costs it the difference (its product's decode
  arithmetic, for one) is not measured.
- **The floor.** At `--draft-confidence 0` both drafters gain tokens per target pass (3.34 to 3.45
  against 3.00 to 3.07) and decode slower on every request on both cards: each verification
  carries all five drafts, and the extra rows route to more experts.
- **Memory.** The server's resident host memory peaked at 115.6 to 116.0 GiB in every arm.

One run per row (the short answer's rate is the mean of its two warm runs); no spread is measured.

### The drafter's experts

`--draft-experts N` keeps on the card each drafter block's N experts that the drafter routes to
most, and routes the block among those N; the other experts stay in pinned host memory and the
drafter never reads them. The order is Basalt's (MIT), counted on live runs of the drafter. `0`
keeps every expert on the card. The default is 64 with the STQ drafter and host or disk experts,
whose expert cache takes the memory the drafter gives back, and every expert otherwise: with every
expert on the card nothing takes it, and Unsloth's drafter was not measured. Drafts change, verified tokens do not: the target verifies every
draft as before. Each block must keep at least the 3 experts a row routes to.

On November 10, 2026, the Coder build's STQ drafter ran on an RTX 4090 (450 W, a RunPod host with
a 32-core EPYC 7532) with host experts and on an RTX PRO 6000 Blackwell Workstation (600 W, a Vast
host) with every expert on the card. One CLI request, greedy, thinking off: a code request
answered with 300 tokens on the RTX 4090 and 256 on the RTX PRO 6000. The output bytes were the same
in every run on a card:

| card | kept a block | drafter experts on the card | expert cache | decode | drafts accepted |
|---|---:|---:|---:|---:|---:|
| RTX 4090 | no drafter | | 11.6 GiB, 1,824 slots | 35.1 / 35.1 tok/s | |
| | 128 | 3,262 MiB | 7.95 GiB, 1,374 slots | 42.2 / 42.5 tok/s | 221 of 263 |
| | 64 | 1,631 MiB | 9.53 GiB, 1,571 slots | 47.3 / 47.4 tok/s | 222 of 261 |
| | 32 | 815 MiB | 10.3 GiB, 1,670 slots | 45.1 / 45.2 tok/s | 207 of 267 |
| RTX PRO 6000 | 128 | 3,262 MiB | | 173.4 tok/s | 184, 77.0% of drafts |
| | 64 | 1,631 MiB | | 175.9 tok/s | 184, 79.0% of drafts |
| | 32 | 815 MiB | | 165.5 tok/s | 177, 75.6% of drafts |
| RTX PRO 6000 Server, no Engram table | 128 | 3,262 MiB | | 163.2 tok/s | 223, 76.9% of drafts |
| | 64 | 1,631 MiB | | 155.9 tok/s | 219, 72.8% of drafts |

With host experts the memory the drafter gives back goes to the expert cache: 64 kept decode 12%
faster than all 128, 32 kept accept fewer drafts. With every expert on the card nothing takes that
memory: 64 decoded 1.4% faster than 128 on the Workstation card and 4.5% slower on the Server card
(a 300-token answer, `--no-ngram-table`, the same bytes either way), one run each, so device
experts keep all 128.
