# Mistral 5 Nano Preview

[NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
is Mistral and NVIDIA's 95.2B model with 6.7B active parameters. NInfer runs this Nano geometry
on one CUDA GPU, or with its host or disk experts divided over several
([expert parallelism](#expert-parallelism)). The [v4 artifact](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all)
contains the language model, Tekken v15 tokenizer, chat template, Pixtral image encoder and
one multi-token prediction (MTP) block. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
applies. [Flash 422B-A24B Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
has the same blocks at larger dimensions (hidden 5632, 92 layers, 512 experts of width 7168, ten a
token). The converter and the engine take its geometry from the source and the artifact, and the
kernel test checks every Mistral 5 kernel at Flash's shapes against its oracle. An artifact of an
abliterated Flash is a [work in progress](#flash-422b-a24b).

## Run

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer --local-dir models
model=models/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
ninfer "$model" --expert-residency host --max-context 512 --reasoning-effort low \
  --max-new 80 --temperature 0 --prompt 'What is the capital of France? Reply with only the city name.'
```

The [launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#mistral-5-nano)
starts the API server. Choose the expert placement for your machine.

- `--expert-residency host` keeps 44.6 GiB of routed text experts in pinned RAM. Use
  `--expert-host-mib N` to cap pinned experts; the rest stay in locked host memory
  (`--expert-locked-mib`) or are read from the file.
- `--expert-residency disk` reads selected experts from the file into bounded buffers, [through the
  system's page cache](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read).
  Use a fast local SSD, or a machine with about 60 GiB of free RAM for the file.
- `--expert-residency device` keeps all text weights on the GPU. They take about 51.7 GiB
  before the context, workspace, image encoder and drafter.

With host or disk placement, the device holds about 5.6 GiB of fixed text weights, banks for
one or two layers' experts, and a cache sized from free memory. The 1.5 GiB token embedding then
stays in mapped RAM, where the GPU reads the rows it needs; `--embedding-residency device` puts it
on the GPU. The GPU copies and runs part of the
experts a decode step misses in the cache while CPU threads compute the others from the host
copy, bit for bit as the GPU would. Each sequence's attention and indexer rows then take device
memory only as far as its position reaches, in 2 MiB pages, beside an expert cache that returns
experts to make room for them and takes the room back when a sequence ends; the start log reports
the rows' upper bound. Where the sequences' rows cannot all reach `--max-context` even with the
narrowest prompt chunk, but one whole context fits, the sequences share the room there is, as
Flash-Next's share their sparse-attention KV: a warning names the positions they share, a request
holds the rows of its prompt and output while it runs and waits in the queue while they do not
fit, and idle sequences give theirs back, their state going to the context cache first. No running
request is stopped for another. `--expert-cache-mib N` sets a fixed cache budget on **each GPU**
and reserves every sequence's whole context. Even at zero, each GPU needs a layer bank for misses
and the delivery metadata. The startup error lists these separately. Resident Vision weights
count toward the weights on the first GPU. Omit the option for automatic sizing.
With CUDA graphs enabled, slots 0 and 1 each replay single-token decode, verification up to
four tokens and individual MTP steps. When both decode together or each verifies one draft,
the executor can replay either slot order. Each request keeps its own rollback state.
Other batch shapes and batches with active LoRA scales use individual kernel launches.
Limiting capture to the first two slots bounds startup memory as concurrency grows.

The device also keeps 320 MiB free for the CUDA graphs that the run captures
(256 MiB with `--no-cuda-graph`, for the kernels CUDA loads at their first launch), as the other
families with an executor of their own do, and with growing rows another 256 MiB for their next
pages; a start that cannot keep it reports the memory it lacks. The cache starts with the experts that a recorded
[routing profile](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html) names most often, then follows the request's own routes; Nano's halves every expert's count each
four decode passes. `--expert-dma-share auto` (the default) splits them by measured
CPU and bus speeds, `1` copies every miss, and `--expert-cpu-threads N` sets the threads.
`--expert-route-bias B` (lossy, one GPU) adds `B` to the sigmoid score of each expert the GPU holds
when a decode or verification call picks a layer's ten experts
([route bias](https://iamwavecut.github.io/ninfer-all/docs/options.html#route-bias-toward-held-experts)). Pipeline
stages are unavailable for this model.
A long prompt then runs layer by layer. Up to 65,536 tokens pass one layer in chunks of 8192
before the next, so each layer's 1.6 GiB of experts cross the bus once per span, on a copy stream of
their own while the previous layer's chunks compute. After decode borrows the two layer
banks for cache slots, a call that routes all 512 experts without CPU operands can reclaim
both banks. It does this when a previous pass identified the next layer, so its transfer can
start during the first layer.

A transfer test on a 350 W RTX 3090 (PCIe 4 ×16, Linux, CUDA 13.4) used four synthetic
layers with Nano's two 1,671,168-byte arrays per expert. Each layer routed all 512 experts
twice. Between spans, four decode passes routed five experts per layer. With pinned RAM
and no persistent cache, prefetch covered three layers instead of two. Across five
resumed spans, the median wait for layer two fell from 65.16 to 51.79 ms. The first wait
rose from 65.44 to 66.09 ms. The median span took 275.00 instead of 287.50 ms and copied
6,845 instead of 6,828 MB. The cold span took 275.71 instead of 275.35 ms. This test
checks transferred data and excludes model arithmetic.

On a full Nano model (RTX 3090, 350 W, PCIe 4 ×16, Linux, CUDA 13.1), each
request read the same 8,239 tokens without prompt reuse and decoded 32 tokens
with greedy sampling and no drafts. The test used two banks, no persistent
cache and `--expert-dma-share 1`. The two settings differ only in whether
a full layer takes the second bank back early. This happened once per
repeated request and raised the number of prefetched layers from 26 to 27.

After one initial request per placement, four pairs alternated the order of
the two settings. Each cell gives separate medians before → after. Transfers
count bytes sent to the GPU. Model time includes the prompt and decode.

| Experts | First token (s) | Decode (s) | Model time (s) | Transfer (GB) |
| --- | ---: | ---: | ---: | ---: |
| Host | 2.571 → 2.411 | 0.852 → 0.825 | 3.464 → 3.236 | 57.05 → 57.14 |
| Disk | 4.071 → 4.108 | 1.387 → 1.426 | 5.475 → 5.567 | 56.84 → 56.90 |

With host experts all four first tokens arrived sooner. Model time fell in
three pairs and rose by 2.0% in one. Decode alone took up to 13.2% longer.
With disk experts the first token arrived sooner in two pairs and later in
two. Model time fell in three pairs but rose by 4.4% in one. The median of
the paired changes was −0.7%, while the separate medians above increased.
Decode alone took up to 8.2% longer. The first request took 3.34 seconds on
host and 19.00 on disk. The repeated disk reads could use the OS page cache.
These timings do not cover the automatic GPU cache or a CPU share of misses.

All 18 runs returned identical token IDs. Those 32 tokens contained no
user text. A separate check on the same document used low effort, a
four-token thinking budget and a 96-token limit. Across three runs per
placement, including each setting after decode, all 96 IDs matched. All
67 content tokens had identical log probabilities and top alternatives,
including the FP32 bits of each alternative's log probability.

The start log names the span. Free memory bounds it, because the span's residual
streams take 36 KB a token. Beside the automatic cache, the span's streams and the workspace of a
chunk wider than 2048 tokens come from the expert cache while the prompt runs, and go back to it
for decoding. On an RTX 5090 a 64,000-token prompt got its first token after 5.8 s instead of 6.8 s
in chunks of 2048, and an RTX 3090 after 17.5 instead of 19.6 s.

On a 16 GB RTX A4000 with CUDA 12.8, the CLI ran a 512-token context with host experts
for text, text with three MTP drafts, and images with up to 128 cells. The GPU weights
took 9.31, 9.46 and 12.4 GiB respectively. The server also ran an image request with
disk experts and a 2048-token context on this card.

`ninfer-serve --kv-page-budget N` keeps the attention layers' rows of every sequence in one pool of
N MiB instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).
With host or disk experts the pool takes the place of the growing rows and of the shared room
above: its budget is fixed at startup, and requests wait for its pages as they wait for that room.

### Using the transfer banks as a cache

On an RTX 5090 (575 W, PCIe 5 ×16, Linux, CUDA 13.4.92), a separate test
kept a 12,288 MiB expert cache and compared the current policy with lending
disabled in a test build. The model read the same 2,392 tokens in chunks
of 2,048 and generated 64 tokens without drafts. It used greedy sampling,
8,192 context tokens and `--expert-dma-share 1`. All eight runs returned
the same output IDs. Each row gives the two runs in execution order within
a placement. The first and fourth runs used lending.

| Experts | Lending | Prompt ms | Decode tok/s | Transfers MiB |
|---|---|---:|---:|---:|
| Host | On | 655 / 642 | 118.2 / 118.2 | 52,785 / 52,795 |
| Host | Off | 642 / 643 | 98.1 / 98.1 | 58,880 / 58,902 |
| Disk | On | 6,500 / 1,400 | 28.6 / 56.8 | 51,532 / 51,873 |
| Disk | Off | 3,300 / 1,400 | 41.7 / 44.0 | 57,783 / 57,914 |

With host experts, lending cut transfer volume by 10.4% and raised decode
throughput by 20.5%. The mean prompt rate fell from 3,725 to 3,690 tok/s.
With disk experts the first run was also the slowest. The page cache was
not controlled, so the disk timings do not establish a speed gain.

## Prompts and generation

The chat template accepts text and images. Reasoning effort can be `low`, `high` (default)
or `max`. The model can emit a reasoning block even at low effort. `--no-thinking` selects
low effort. The sampler uses temperature 1, top-p 1 and min-p 0.005 with NInfer's 64-candidate
limit. Video is unavailable. Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-OpenUncensored-LoRA-NInfer-all) with an unedited Mistral 5 Nano base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

`--lora` loads llama.cpp LoRA adapters that remove up to four
directions from each decoder layer's mixer output and dense or shared-expert FFN output, which a
request scales with `lora` ([LoRA adapters on Mistral 5](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5)).

By default, the next user message removes earlier assistant reasoning from the prompt.
The model still sees its reasoning while it waits for tool results in the current turn.
Use `--preserve-thinking` or set `preserve_thinking` to true on a request to keep earlier
reasoning. The engine also applies this rule to files with older embedded templates.

Typed decisions and reranking read the first answer token after an empty `[THINK][/THINK]` block.
Ordinary chat at low effort still lets the model open a thought.

Tool calls follow mistral-common's v15 encoding. The tools come before the first user turn, an
assistant's calls follow its text as `[TOOL_CALLS]NAME[ARGS]{...}` without call ids, and each
result is a `[TOOL_RESULTS]` block in the order of the calls. The model writes its calls after its
answer's text; text after the calls predicts a tool result and is dropped. A call whose arguments
are not one JSON object, or that the output limit cuts off, stays in the content. With
`--structured-output`, strict tools, a forced function and a response format beside tools constrain
the calls with a grammar; a response format leaves no room for a reasoning block. Without it, Chat
Completions runs strict tools non-strict and refuses a response format
([structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html#structured-output)).

A structured response defaults to final content only. Without a reasoning setting or budget
on the request, the server selects low effort even with `--default-reasoning-effort high`.
An explicit request can set high effort in the prompt, but the grammar still requires final
content from the first token. The default JSON Schema settings are
`[MODEL_SETTINGS]{"json_schema": SCHEMA, "reasoning_effort": "low"}[/MODEL_SETTINGS]`, as
mistral-common and Mistral's vLLM fork write it; a JSON object format puts
`{"anyOf": [{"type": "object"}, {"type": "array"}]}` there. Serving's format instruction is added
to the system prompt as for the other families; `--no-structured-output-instruction` leaves the
prompt as vLLM writes it. The published files carry this template since 2026-12-18. A copy
downloaded earlier has one without tool calls and response formats: download the file again or
pass `--chat-template tools/chat_templates/mistral5.jinja`.

```bash
ninfer "$model" --expert-residency host --vision \
  --vision-max-merged 128 --messages examples/cli/messages/image_natural.json
ninfer "$model" --expert-residency host --spec mtp --draft-tokens 2 \
  --prompt 'Write a Python function to sum a list.'
```

The 30-layer image encoder holds 3.05 GiB of BF16 weights. With `--vision-residency resident` they
stay on the GPU. With `overlay` (the default when the routed experts are in RAM or on disk) its
blocks stay in pinned host memory and pass through two 104 MiB device slots, one block copied while
the one before it computes; only the patch embedding, the merger and the projector (about 0.1 GiB)
stay on the GPU, and the encoder's answers are the same. Each layer's attention, 16 heads of 128,
runs in the dense flash kernel without a score matrix: on an RTX 3090 a 1,280x960 image (6,440
patches) took 0.50 s, against 1.10 s with cuBLAS products around a separate softmax. `cpu` is
refused. It uses 14-pixel patches, two-dimensional rotary positions and a learned 2 × 2 merger.
One cell takes one token. Each row has an extra separator, with an image end token on the last
row. The default upper bound is 3025 cells per image. The processor also applies the context
limit. Causal scoring accepts text.

Without `--spec`, one request at a time with its experts on the GPU, in RAM on Volta and newer
cards, or on disk on those with at least 30 GiB of memory, drafts two tokens a round with the MTP
block. With RAM or disk experts a round ends at the first draft at or below 0.5
(`--draft-min-p 0.5`), on Turing at or below 0.8; `--spec none` turns it off. Beside the drafts a
round verifies a context lookup of 8 tokens (`--lookup-ngram 8`), which proposes where the reply
repeats its context. On an RTX PRO 6000 Blackwell Server, 512 greedy tokens of code, prose,
arithmetic and a file edit, three runs each, decoded 234.1, 234.8, 277.0 and 251.0 tok/s with it and
234.4, 222.1, 271.6 and 253.3 without it with device experts, and 206.5, 209.1, 240.2 and 217.7
against 206.6, 197.6, 235.4 and 221.2 with RAM experts, and 209.3, 212.2, 243.6 and 220.0 against
209.4, 199.4, 238.2 and 221.0 with disk experts. With RAM experts two requests at once draft too:
on an RTX 3090, two clients each sending those four prompts for 512 tokens decoded 120.2 tok/s
together against 109.7 without drafts, and 117.7 against 108.7 at the release's sampling; four
clients decoded 125.5 against 137.2 and eight 182.2 against 188.9, so more requests run without
drafts, as several requests do with device or disk experts. Disk experts on cards with less
memory and RAM experts on Pascal run without drafts: a verification needs more experts than a
step, and a smaller GPU cache misses more of them. After 4,096 tokens, with the file in the page cache and
256 new tokens, two drafts decoded 125.2 instead of 110.2 tok/s on an RTX 5090 and 55.6 instead of
49.4 on a Tesla V100 32 GB, both with about 60% of the experts in their caches, but 42.1 instead of
44.3 on an RTX 3090, whose 24 GB held 43%. The block pairs a token embedding with the preceding
hidden state, has its own sparse attention cache, and shares the target embedding. It drafts through
a Q4_0 copy of the output matrix that the artifact stores beside it (0.42 GiB); `--full-draft-head`
takes the BF16 matrix instead, as an artifact without the copy does. `--spec mtp --draft-tokens N`
takes one to three drafts; [two were fastest](#measurements). With `--adaptive-mtp` each round
drafts one to `--draft-tokens`, the width with the most committed tokens a second by the drafts'
measured survival and the measured round times
([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)),
and verifies every draft the floor keeps. It is not faster than the default: on an RTX A6000 with
host experts, 512 greedy tokens of code, prose, arithmetic and a file edit decoded 86.0, 78.2, 103.8
and 101.4 tok/s with `--adaptive-mtp --draft-tokens 2`, and 82.6, 76.8, 110.1 and 104.2 with three,
against 86.9, 78.3, 104.0 and 103.6 with the default. The engine verifies them with the target's
BF16 matrix. A verification keeps the recurrent state after each token, so a round that rejects
drafts continues from the last accepted one without another pass. The startup log gives the size
of the verification trail. All slots share it. One decoding request can use the full draft width,
two or three use at most one draft each, and four or more decode without drafts. With seven lookup
drafts and two MTP drafts, the engine therefore reserves seven intermediate states in total,
including at `--max-concurrency 8`. `--lookup-ngram N` sets the
lookup's length beside `--spec mtp` too. The engine ignores `--ngram-draft-tokens` for this drafter.

## Measurements

Each row is one greedy `ninfer` request with a document of the given length and 128 new tokens, on
the MXFP4 file with 12-bit dense matrices. The context is 65,536 tokens, and 1,048,576 for the
million-token document. The CLI summary gives both rates. Every card ran at
its default power limit.

| Card | Experts | Input tokens | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell Workstation, 600 W | GPU | 4,096 | 0.39 s | 10,600 | 221.3 | 300.0 |
| | | 64,000 | 4.4 s | 14,500 | 212.2 | 318.1 |
| | | 1,000,000 | 91.7 s | 10,900 | 146.6 | 191.6 |
| | RAM, 44.6 GiB GPU cache | 4,096 | 0.42 s | 9,860 | 184.8 | 245.8 |
| | | 64,000 | 5.7 s | 11,200 | 174.8 | 272.7 |
| | Disk | 4,096 | 0.42 s | 9,790 | 182.9 | — |
| | | 64,000 | 5.7 s | 11,200 | 178.5 | — |
| RTX 5090, 575 W | RAM | 4,096 | 0.53 s | 7,770 | 175.0 | 225.9 |
| | | 64,000 | 5.6 s | 11,400 | 169.7 | 214.5 |
| | Disk | 4,096 | 0.96 s | 4,280 | 127.2 | — |
| | | 64,000 | 5.6 s | 11,400 | 131.0 | — |
| RTX 4090, 450 W | RAM | 4,096 | 1.4 s | 2,910 | 101.9 | 119.7 |
| | | 64,000 | 7.8 s | 8,200 | 100.8 | 114.6 |
| | Disk | 4,096 | 1.9 s | 2,210 | 70.9 | — |
| | | 64,000 | 7.9 s | 8,150 | 72.4 | — |
| A100 PCIe 40 GB, 250 W | RAM | 4,096 | 0.84 s | 4,850 | 103.1 | 126.5 |
| | | 64,000 | 11.5 s | 5,560 | 99.8 | 142.4 |
| | Disk | 4,096 | 1.1 s | 3,770 | 86.8 | — |
| | | 64,000 | 11.6 s | 5,540 | 89.0 | — |
| RTX 3090, 350 W | RAM | 4,096 | 1.6 s | 2,610 | 81.0 | 95.3 |
| | | 64,000 | 16.5 s | 3,880 | 79.1 | 95.4 |
| | Disk | 4,096 | 2.3 s | 1,750 | 48.5 | — |
| | | 64,000 | 17.0 s | 3,760 | 47.2 | — |
| Tesla V100 SXM2 32 GB, 300 W | RAM | 4,096 | 2.4 s | 1,690 | 64.8 | 78.7 |
| | | 64,000 | 24.5 s | 2,610 | 63.7 | 80.4 |
| | Disk | 4,096 | 2.4 s | 1,740 | 52.6 | — |
| | | 64,000 | 24.5 s | 2,610 | 51.5 | — |
| Quadro RTX 6000, 260 W | RAM | 4,096 | 3.2 s | 1,290 | 53.1 | 63.2 |
| | | 64,000 | 26.6 s | 2,410 | 53.3 | 63.7 |
| | Disk | 4,096 | 3.2 s | 1,300 | 35.2 | — |
| | | 64,000 | 26.8 s | 2,390 | 35.4 | — |
| Tesla P40, 250 W | RAM | 4,096 | 8.9 s | 462 | 22.0 | 21.4 |
| | | 64,000 | 157.0 s | 408 | 21.7 | — |
| | Disk | 4,096 | 8.9 s | 462 | 21.1 | — |
| | | 64,000 | 157.1 s | 407 | 20.6 | — |

The RTX 5090, RTX 4090 and RTX 3090 rows are from release 2026-12-19.10, the RTX PRO 6000 and A100
rows from release 2026-12-19.3, the V100 and Quadro RTX 6000 rows from release 2026-12-19.6 and the
P40 rows from release 2026-12-18.8. The cache format changes the prompt rate on the V100 and the Quadro RTX 6000, whose
FP16 tensor cores score E4M3 index keys and attend over E4M3 rows: with `--kv-dtype bf16` a
64,000-token prompt reads at 1,920 tok/s on the V100 against 2,610 with E4M3, and at 1,630 tok/s on
the Quadro RTX 6000 against 2,410; at 4,096 tokens and in decode the two formats differ by less than
4%. The time to the first token and the prompt rate are from the request without drafts. With RAM
experts they depend on the bus, with disk experts on the drive and the system's page cache; a file
that has to come from the drive reads at the drive's speed. Disk rows vary between runs. The
4,096-token disk rows are medians of three runs: 0.94 to 1.01 s to the first token and 126.9 to
128.7 tok/s on the RTX 5090, 1.8 to 2.0 s and 65.5 to 71.0 tok/s on the RTX 4090, 1.1 s and 85.7 to
89.3 tok/s on the A100, 2.3 to 2.5 s and 47.9 to 49.6 tok/s on the RTX 3090, 2.4 s and 51.7 to 52.7 tok/s
on the V100, 3.1 to 3.2 s and 34.6 to 36.7 tok/s on the Quadro RTX 6000; the PRO 6000's three runs
differed by less than 2%. Two drafts decode slower than none on the Tesla P40 (21.4 against 22.0
tok/s, 59.4% accepted; 21.2 with `--draft-min-p 0.8`). Cards before Ampere have no BF16 tensor
cores. The V100 and the Quadro RTX 6000 multiply a prompt's dense matrices and routed experts on
their FP16 tensor cores with FP32 sums; the P40 multiplies them in FP32. The million-token context
takes 5.18 GiB of GPU memory, 6.48 GiB with MTP (10.1 and 11.4 GiB with `--kv-dtype bf16`). With 256
new tokens after the 64,000-token prompt, the RTX 3090 with RAM experts decodes at 72.1 tok/s, and
at 94.6 tok/s with two drafts.

Drafts a round on the PRO 6000 with the experts on the GPU, 256 new tokens; every answer is the same:

| Draft head | Prompt tokens | No drafts | One | Two | Three |
|---|---:|---:|---:|---:|---:|
| Q4_0 | 2,082 | 163.6 | 218.9 | 236.7 | 222.0 |
| BF16, `--full-draft-head` | 2,082 | 163.6 | 201.5 | 206.7 | 191.3 |
| Q4_0 | 32,768 | — | 209.6 | 239.9 | 232.8 |
| BF16, `--full-draft-head` | 32,768 | — | 195.3 | 211.2 | 197.7 |

`ninfer-serve` with `--max-concurrency 8` and different greedy requests of 200 tokens each, all
started together. The rate is the sum over the requests; every answer equals the one its request
gets alone:

| Card | Experts | 1 request | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | GPU | 167.9 | 275.1 | 403.7 | 564.6 |
| | RAM, 16 GiB GPU cache | 124.9 | 229.9 | 329.0 | 430.0 |
| RTX 3090 | RAM, automatic GPU cache | 63.2 | 103.7 | 140.1 | 166.4 |

### Expert activation precision

A Linux CUDA 13.4 experiment on an RTX 5090 at 575 W used two signed
bytes per activation and two integer dot products per group of four.
For each block of 32 BF16 inputs it divided the largest absolute value
by 32,639, rounded each scaled input to the nearest integer and split
that integer into a signed high byte and a signed remainder. The MXFP4
codes and scales stayed intact. The down projection quantized the BF16
output of the capped squared ReLU the same way.

The table gives median times in microseconds for both projections together.
Each request row selects ten experts. Three rows either reuse the same
ten experts or select 30 distinct experts. The test used the first 30 Nano
experts from one layer and synthetic weights at Flash dimensions, with
synthetic inputs in both cases. Twelve rotating triples of 16 calls reused
the same weights. Compilation and model downloads ran concurrently.

| Shape | Rows | Experts | BF16 | Separate quantization | Quantization inside each tile |
|---|---:|---:|---:|---:|---:|
| Nano | 1 | 10 | 23.30 | 23.04 | 30.85 |
| Nano | 3 | 10 | 48.51 | 45.82 | 76.67 |
| Nano | 3 | 30 | 51.39 | 47.74 | 66.94 |
| Flash | 1 | 10 | 86.78 | 83.58 | 117.38 |
| Flash | 3 | 10 | 161.92 | 143.49 | 262.75 |
| Flash | 3 | 30 | 240.74 | 232.16 | 330.34 |

Separate quantization shortened all 72 paired times, by 0.55–11.54%.
Quantizing inside each tile increased all 72 by 29.85–62.93%. The two
variants agreed exactly. Against a double-precision reference for each
representation, the largest relative L2 error over 64 sampled rows per
projection and pair was 3.8 × 10⁻⁷. Against BF16, the down outputs
differed by 0.066–0.144% in relative L2. The engine retains BF16.
These operation times exclude routing, transfers and the rest of the model.

### CPU work distribution for one token

With 12 or 16 CPU threads and a single token, the CPU normally divides the
rows of all selected experts together. Flash has an AVX-512 exception below.
A task may finish one expert and start the next. Every row stays on one thread.
Each projection has a barrier before the next phase. Other thread counts
and calls with several tokens divide each expert
separately, with about three tasks per thread across all experts.

The table gives the median percentage reduction in CPU product time against
the separate division. The two numbers in a cell give the first and second
series. The first ran alongside the GPU kernel test. The second ran after that
test. Each series used 16 alternating pairs per cell, four calls per sample,
on an AMD EPYC 7B13 with pinned threads, Linux and the AVX2 backend. The test
used synthetic MXFP4 weights and BF16 inputs at the model shapes. The same
weights served repeated calls. Each call processed the CPU share of ten routed
experts, including both projections, the activation and BF16 stores.

| Model | Threads | 1 expert | 3 experts | 7 experts | 10 experts |
|---|---:|---:|---:|---:|---:|
| Nano | 12 | 12.9 / 19.9 | 4.3 / 6.5 | 5.4 / 5.0 | 16.5 / 9.4 |
| Nano | 16 | 10.4 / 12.9 | 5.7 / 7.0 | 20.8 / 21.5 | 20.7 / 15.5 |
| Flash | 12 | 7.3 / 8.0 | 2.6 / 2.9 | 5.2 / 5.9 | 16.4 / 9.0 |
| Flash | 16 | 5.6 / 7.3 | 1.7 / 3.3 | 22.5 / 22.6 | 13.8 / 13.0 |

The combined division took less time in 248 and 243 of 256 pairs respectively.
The largest individual increases were 86.8% on Flash and 54.0% on Nano.
All output bytes matched the separate division, including untouched GPU pairs.
The Nano and Flash kernel tests also compared the CPU products bit for bit
with the RTX 4090 at 12 and 16 threads. These timings exclude transfers,
routing and the rest of the model. Other CPUs can have different costs.

On a second host (EPYC 9654, AVX-512 VNNI), the combined division reduced
median product time by 3.3–20.4% on the eight Nano cases. A single Nano
sample took 195.5% longer. The larger Flash experts showed a crossover.
The table gives the median percentage change in time for each CPU share
of the ten experts, with the same 16 alternating pairs. Negative is faster.

| Threads | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | −8.7 | −4.6 | −2.7 | −12.8 | −6.6 | +2.3 | +3.9 | +22.9 | +20.6 | +13.5 |
| 16 | −6.3 | −1.8 | −2.4 | −8.8 | −4.7 | −14.0 | +9.4 | +8.8 | −0.3 | +4.4 |

Flash keeps the per-expert division on this backend starting at six experts
for 12 threads and seven for 16. At nine experts and 16 threads the combined
division won eight pairs and lost eight. The largest Flash increase in a
single pair was 56.3% at eight experts and 12 threads. The selected paths
matched the separate division byte for byte at every count from one
through ten for both models and both thread counts. These measurements
do not establish a speed change for a full generation.

### AVX2 host experts

For a single input to a CPU expert, the AVX2 kernel uses byte shuffles to decode MXFP4
codes. F16C widens the exact half values to FP32 before the scale multiplication. Two to
four inputs share a scaled lookup table as before. Both paths use the same FP32 sums,
activation and BF16 rounding as the GPU. The AVX2 backend already requires F16C.

Reduction in median time for one matrix on one CPU core. Each of twelve alternating pairs
uses sixteen matrices. Inputs are synthetic. The EPYC run uses the first 32 up and down
matrices from the Nano artifact. The remaining weights are synthetic, including all Flash
weights.

| CPU | Nano up | Nano down | Flash up | Flash down |
|---|---:|---:|---:|---:|
| EPYC 7V13 | 10.8% | 9.7% | 10.1% | 10.6% |
| Ryzen 9 5900 | 11.3% | 12.1% | 11.6% | 11.9% |

The new path took less time in 95 of 96 pairs. One Flash up pair on the EPYC took 1.16%
longer.

For the CLI comparison, Nano used host experts on the EPYC and an RTX 4090 at 450 W
(Linux, CUDA 13.4.92, context 8,192, FP8 KV, 12.1 GiB expert cache, 15 CPU workers).
Each cell compares two runs per build in ABBA order on a greedy arithmetic request
with 192 generated tokens and default drafting. Times exclude loading. A DMA share of zero
assigns eligible misses to the CPU. All four runs per setting returned identical
token IDs and text.

| DMA share | Input tokens | First token, s | Prefill tok/s | Decode tok/s | Total request, s |
|---|---:|---:|---:|---:|---:|
| auto | 223 | 0.856 → 0.842 | 261 → 265 | 130.7 → 136.0 | 2.318 → 2.247 |
| 0 | 223 | 0.837 → 0.841 | 267 → 266 | 108.9 → 115.0 | 2.590 → 2.502 |

With `--expert-dma-share auto`, the CPU handled 4.7% to 5.0% of expert routes.
Decode throughput changed by +8.33% and −0.02% in the two pairs. The automatic split
depends on measured CPU and transfer speeds.

With `--expert-dma-share 0`, the CPU handled 11.8% of expert routes.
Decode throughput changed by +5.62% and +5.42% in the two pairs.
Time to first token increased by 0.50% on average. Two pairs on one prompt cannot
predict a gain across prompts and hosts.

## Expert parallelism

`--tensor-parallel` divides the 512 routed experts of every layer, the MTP block's included, over
the GPUs that `--devices` names. The experts stay on the GPUs (`--expert-residency device`) or in
RAM or the files (`host`, `disk`):

```bash
ninfer "$model" --devices 0,1 --tensor-parallel --expert-residency host \
  --prompt 'Write a Python function to sum a list.'
```

With host or disk experts, each GPU serves one range of experts with transfer banks, a device cache
and a copy stream of its own, and copies its misses from pinned RAM or the file. With device
experts, each GPU holds its share of every layer's experts: a run of consecutive experts
(`--expert-placement contiguous`, the default), or with `hot` each layer's most routed experts on
the first GPU, ranked by the `--expert-profile` counts or the artifact's embedded counts. The first
GPU holds the other weights, the context and the head. It routes each call and sends the tokens'
768-wide latent rows with their routes to the other GPUs, which return a BF16 product row for each
of their pairs. The first GPU combines a token's ten rows in the order one GPU uses, so the answers
are those of one GPU, bit for bit. The start log names each GPU's experts. `--tensor-split` sets
the shares. The [automatic split](https://iamwavecut.github.io/ninfer-all/docs/memory.html#memory-plan)
uses cache room and the measured bandwidth of the copies the split needs. The first GPU must
hold at least one expert. `--expert-dma-share` and
`--expert-cpu-threads` are refused with `--tensor-parallel`.

Device, host and disk experts take a prompt in chunks of 8,192 rows. Rows round with their chunk,
so a narrower `--prefill-chunk` can change the answer to a prompt longer than its chunk. With the
same chunk, a 64,000-token prompt got the same greedy answer from device and host experts (RTX PRO
6000, chunks of 2048) and from host and disk experts (RTX 5090 and RTX 3090, chunks of 8192).

Two Quadro RTX 6000 cards at 250 W against one of them, greedy requests with 128 new tokens; every
answer is the same:

| Experts | Input tokens | GPUs | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| RAM | 4,096 | 1 | 5.6 s | 735 | 35.5 | 33.0 |
| | | 2 | 3.4 s | 1,190 | 49.0 | 47.3 |
| | 64,000 | 1 | 113.5 s | 564 | 32.7 | — |
| | | 2 | 80.7 s | 793 | 42.0 | — |
| Disk | 4,096 | 1 | 5.6 s | 727 | 26.0 | — |
| | | 2 | 3.4 s | 1,200 | 47.1 | — |
| | 64,000 | 1 | 132.9 s | 482 | 25.4 | — |
| | | 2 | 82.3 s | 777 | 42.6 | — |

The two cards cache 31.0 GiB of experts against 9.95 GiB on one, and each copies its misses over
its own bus. The disk rows read the file from the page cache. Two drafts decode slower than none
on these cards, with one GPU and with two.

Two RTX A6000 cards at 300 W on PCIe gen3 x16 against one of them, greedy requests with 128 new
tokens, one run each, 2026-12-18:

| Experts | Input tokens | GPUs | First token | Prompt tok/s | Decode tok/s | Two MTP drafts, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| RAM | 4,096 | 1 | 1.3 s | 3,100 | 90.1 | — |
| | | 2 | 1.2 s | 3,450 | 92.7 | — |
| GPU | | 2 | 1.1 s | 3,710 | 151.8 | 151.4 |
| RAM | 64,000 | 1 | 18.4 s | 3,510 | 84.5 | — |
| | | 2 | 17.5 s | 3,690 | 89.2 | — |
| GPU | | 2 | 15.1 s | 4,270 | 145.6 | 145.5 |

With device experts, two MTP drafts did not raise the decode speed. With Vision at a 32,768-token
context, the first A6000 used 39,390 MiB and the second 24,730 MiB; with the Vision tower in pinned
RAM (`--vision-residency overlay`), the first used 36,484 MiB, and each image request took 94 to
116 ms longer. `hot` placement decoded slower than `contiguous` on these cards, with the same
answers (128 new tokens, one run each):

| `--tensor-split` | `contiguous`, tok/s | `hot`, tok/s |
|---|---:|---:|
| default (even) | 152.7 | 139.9 |
| `1,4` | 155.6 | 150.5 |

## Prefix reuse

Continuing a reply requires the same token IDs. Equal token counts can hide different Tekken
splits. Where the returned text is unchanged, the server gives the prompt
[the tokens the model sampled](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#the-tokens-of-earlier-replies).
A client or template can also change the bytes of a tool call when it serializes JSON.
If the replay diverges inside a reply, the recurrent state at its end cannot serve that prefix.
For a reusable reply with at least 1,024 generated tokens already fed to the model when
the first tool call starts, the Engine tries to keep one more checkpoint. It saves the
committed state at that boundary, including any tokens already committed in the same
speculative round. It does this only if the image fits the host cache budget and the
estimated cost of copying it out and back is below the cost of processing the saved reply
tokens again. This consumes host cache space and can evict older images.

A continuation can use that checkpoint only if its prefix matches through the saved
position. An earlier change, a short reply, eviction or a disabled host cache can leave
the previous turn closure as the best match. Use the
[continuation trace](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log)
to locate the first difference.

A text checkpoint includes the recurrent matrices, convolution history and the occupied
rows of each attention and indexer cache. With MTP it also includes the previous hidden
state and the draft cache. With `--host-cache-sharing` (the default) a checkpoint starts with the
cache rows of its whole blocks of 1024 positions, block after block, and ends with the recurrent
state, so a conversation's later checkpoints take the host pages of the blocks an earlier one
saved and copy only the rest. A prompt with images is reused where the same images (by content and
grid) fill the same token spans; a resumed sequence skips the images its state already holds, and
an image the [vision embedding cache](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache)
holds is copied in, not encoded again.

A prompt read whole from its start keeps a checkpoint only where one of its prompt steps ends (with
host or disk experts a step is a span of several 8,192-token chunks), so a short conversation read
whole keeps none. The next request that departs from it keeps one at the departure, rounded down to
256 tokens, and a later request resumes there. A resumed prompt reads the rest in other chunks than
a whole read, which round differently, so its greedy reply can differ from the reply to the same
prompt read whole.

## Model execution

The 72 entries in `hybrid_layer_pattern` describe sublayers. A mixer followed by an expert
sublayer shares a checkpoint index with it. Three residual streams carry activations between
sublayers. A gated delta product with three Householder updates per head retains a recurrent
matrix and three samples of each causal convolution.

For spans of at least 96 tokens the recurrent kernel processes eight tokens
at a time. When the 16-row blocks fit in one wave on SM120, the kernel
copies the next group directly to shared memory while it updates the
current state. This takes 9,344 extra bytes of shared memory per block.
The 32-row kernel and other GPU architectures stage the inputs in registers.

On a 600 W RTX PRO 6000 Blackwell Workstation Edition (Linux, CUDA 13.4.3,
SM120a), the 16-row kernel took 0.34–0.89% less time for Nano and
0.36–0.85% less for Flash. The medians cover ten paired samples at
96, 256, 257, 512, 1,024, 2,048 and 4,096 tokens. All 140 pairs favored
direct copies. All output and state bytes matched after two calls.
The effect on a complete prompt is smaller. On the same card with
resident Nano experts and a 4,013-token prompt, six reads in each of two
processes per setting took 3.908 s of prefill with direct copies and
3.912 s with registers. Individual changes ranged from 0.30% less to
0.21% more time. The first read in each process took 0.03–0.11% longer
with direct copies. All generated IDs matched at a 48-token greedy limit.

A NoPE attention layer has 16 query
heads and one shared key/value head. It reads all keys through position 2048, then uses
a four-head indexer to select 2048 causal keys. The KV cache and index use E4M3 rounding
in groups of 128. The eight attention layers store the E4M3 codes of a position's keys, values and
index keys with one power of two a 128, 656 bytes: the rounded values without loss, in about half
the bytes of BF16. The attention widens them to BF16 as it loads them. Cards before Ampere, which
attend without tensor cores, widen the codes with integer operations, each row once for two heads,
and a call of up to four tokens divides a token's 2048 positions into 16 parts that run at the same
time. The MTP block's cache holds
BF16 values. These rows are `--kv-dtype fp8`, the default; `bf16` stores the same values in BF16
rows of 1,280 bytes, and the two give the same answers. `int8`, `mxfp8` and `bf16p` store the E4M3
rows too, and `fp16` the BF16 rows. Six formats keep a target layer's keys and values in fewer
bits, with a loss, and its index keys exact: `k8v4` (E4M3 keys, NVFP4 values, 544 bytes), `nvfp4`
(432 bytes), `rk8v4` (Hadamard-rotated INT8 keys, INT4 values, 544 bytes), `rk4v4` (rotated 4-bit
Lloyd-Max keys, 416 bytes), `rk4v4-e8` (416 bytes) and `rk2v4-e8` (352 bytes). Their effect on
answers is measured only by the document questions below. With RAM experts on the RTX 4090 and a
context of 1,048,576 positions, the smaller rows leave the expert cache 6.26 GiB against 1.66: the
64,000-token prompt runs at 5,760 tok/s against 4,390 and decodes at 73.0 tok/s against 69.7. With
the experts on the PRO 6000's GPU, `bf16` decodes 0.4–0.7% faster (193.3 against 192.0 tok/s at
4,096 tokens, 185.0 against 184.2 at 64,000).

`sk4v4`, `sk4v2` and `sk2v2` ([Sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv)) seal a target layer's keys and
values in pages of 64 positions and keep its index keys in E4M3 rows of 144 bytes: 422, 358 and 294
bytes a position. The attention reads the selected positions as runs of four rows with a mask of the
selected ones. On the RTX A6000 with RAM experts and a context of 65,536 positions, the cache takes
402, 370 and 338 MiB against 516 in `fp8`; a prompt of 64,591 tokens prefills at 3,410–3,440 tok/s
against 3,500 and decodes at 112.0–112.3 tok/s against 108.2, and one of 4,114 tokens at 3,110–3,120
against 3,140 and 109.4–112.0 against 110.8. Asked for a fact in that 4,114-token document,
`sk4v4` and `sk2v2` reply as `fp8` does, byte for byte, and `sk4v2` says the document lacks it; in
one of 7,660 tokens `sk4v4` and `sk4v2` give the reply of `rk4v4`, that the document lacks it,
`sk2v2` calls the record that holds it not legitimate, and `fp8` and `rk2v4-e8` find it.

The selection skips every 32 keys whose
largest score is below its bound. The checkpoint specifies up to
1,048,576 positions. Beside an elastic expert cache a sequence's rows grow with its position
([Run](#run)); otherwise each sequence reserves its configured capacity at startup.

The routed branch reads the pre-mixer residual, so neither it nor the mixer reads the other's
result. With the experts on the GPU, a call of up to eight tokens runs the two at the same time, on
two CUDA streams. The router scores 512 experts with a sigmoid,
adds the learned bias for selection, and normalizes the original ten scores to sum to 3.16.
`--experts-per-token N` (1 to 16, lossy, [experimental routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing)) takes `N` experts a token
instead, in the MTP block too, and normalizes their `N` scores to sum to 3.16.
Experts operate at width 768 with a 4096-wide squared ReLU, (16 tanh(x / 16))² of the positive
BF16 product x. As in Mistral's implementation, the routed experts round the clamp
16 tanh(x / 16) to BF16 before they square it. The shared MLP reads the post-mixer residual. The
implementation multiplies BF16 inputs with FP32 sums.
The release stores 112 matrices in BF16 with a power-of-two scale for each 32 values of a row
(`qscale_weight`): the MQA projections, the index queries, the dense and shared-expert MLPs, their
counterparts in the MTP block and its input projection. Its `params.json` declares them MXFP8 (E4M3
values with an E8M0 scale a block of 32), and
[Mistral's vLLM implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/main/vllm/models/mistral/mistral_large5/nvidia)
rounds them to those values at load; its emulation and Marlin kernels then multiply BF16 inputs by
them, as NInfer does. The file stores the same values as
[`mxfp8`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#35-mxfp8),
8.25 bits a weight, and holds the words of 243 other matrices (the head and the recurrent mixers'
projections) in
[12 bits each](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html#37-coded-bf16)
(`bf16_c12_g256`), bit for bit: 2.3 GiB less than BF16 words to store and to read each decode step.
Answers differ from those of a file with the 112 matrices' BF16 words. With RAM experts an RTX 3090
decodes 71.2 tok/s instead of 67.0 after 4,096 tokens and 69.3 instead of 66.4 after 64,000, and
the perplexity of the quick corpus is 4.3613 instead of 4.3629.
The router and the experts' latent projections stay BF16, which the GPU reads faster. A call of up
to eight tokens reads the codes directly. A wider call decodes a whole matrix to BF16 (on Volta
and Turing, whose wide calls multiply FP16 values, on to those) and multiplies it as before, so
both calls multiply by the same weights. In a prompt that runs layer by
layer, a layer's matrices are decoded once for the whole span; with the experts on the GPU, encoded
matrices make a long prompt run in such spans too, of up to 65,536 tokens in chunks of 8192, so that each expert
multiplies four times the rows a launch that chunks of 2048 give it. Host and disk experts take
the same chunks.
A prompt chunk groups its tokens by expert. From sm_80 on, the tensor cores multiply up to 96 of
them by the MXFP4 blocks, decoded to BF16 without rounding. On Volta the GGUF families' FP16 kernel
multiplies them: every E2M1 value times its block's scale is an FP16 value, and each token's input
is an FP16 plane times a power of two. Turing's FP16 tensor cores multiply them in a kernel of
their own: its E2M1 values are FP16 values, and each input row, a token's or an intermediate one,
becomes FP16 times the power of two that brings its largest value below 2^15. The recurrence runs
token by token in FP32: a block of 16 or 32 rows of a head's state takes eight tokens at a time
from shared memory, and a token's three updates need the state only through its three keys' dot
products, whose coupling comes from the keys' inner products computed beforehand. Tensor cores also score a chunk's index queries and run
its attention; Pascal uses FP32 kernels for both steps, Volta and Turing for index keys in `bf16`
or `fp16` rows and for attention over rows other than `fp8`. Their FP16 tensor cores score the
queries against the E4M3 index keys of every other format, and run the attention over `fp8` rows:
E4M3 values are FP16 values, each query row becomes FP16 times a power of two, as an expert's input
row does, and the probabilities enter in three FP16 parts that keep all their bits. Volta and
Turing multiply a wide call's BF16 matrices and inputs as their FP16 values on the tensor cores, as
other families' wide calls do there
([Volta](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#tesla-v100-sm_70)); Pascal
multiplies them as FP32 ones in cuBLAS. With
[`--fast-prefill`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill), lossy
and off by default, a prompt's products of the text layers' matrices round the weights to Q8_0 and
the inputs to Q8_1 and run on the GGUF families' integer kernels, except on Volta and Turing,
which keep their FP16 tensor cores, and the A100 class and cards whose
[profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html) names BF16 (RTX A6000), which keep BF16.
The first device runs the dense products, including with expert parallelism. The
routed experts run as E4M3 products on a card with E4M3 tensor cores (sm_89, Blackwell) and as
int8 products on Ampere (including both the RTX 3090 and the RTX A6000)
([quality trades](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#fast-prefill)).

A call of up to eight tokens multiplies the matrices that share an input in one kernel. On a card
with an L2 cache of 16 MiB or more, such a call also reads the weights of the next projections into
the cache while the mixer runs. Decode steps and verifications of several requests share such calls,
eight tokens at a time: the fixed weights are read once for all of them, and each request's
recurrence and attention advance its own state.

## Checks on a real artifact

These tests skip without an artifact. The numbers below come from the MXFP4 Preview artifact
(`NINFER_MISTRAL5_ARTIFACT`) on an RTX A6000 at its stock 300 W, with host experts unless noted.

- **Wide decode.** `ninfer_mistral5_wide_decode_real_test` (`NINFER_MISTRAL5_EXPERTS=host` or
  `disk`) runs a decode step of 9 to 16 rows. The wide rows give the same bits as the vector route
  and as a step of 9 rows. The prompt route of the same tokens lies up to 1.59 logits away, with
  the same top token in 6 of 8 rows, and each row lies at least 6.3 logits nearer its own sequence
  than any other.
- **Shared prompt passes.** `ninfer_mistral5_shared_prompt_real_test` reads four prompts in one pass
  (6 and 29 tokens, 75 after 50, and 140 after 2,148, past the 2,048 positions the index selects),
  then again with one prompt cut over two passes. Each prompt's logits and the next decode step
  equal those of the prompt read alone, bit for bit, beside any other tokens. The cut prompt after
  2,148 positions moves by 0.34 logits, within the chunk route's own spread (one chunk against two
  of the same prompt: up to 0.59).
- **Prompt spans.** `ninfer_mistral5_prompt_span_real_test` (`NINFER_SPAN_EXPERTS=host` or `disk`)
  reads a prompt after 2,148 tokens as one span and chunk by chunk: the logits and the next decode
  step are equal. With a 4 GiB expert cache (`NINFER_SPAN_CACHE_MIB=4096`), spans of 1,573 and 1,029
  tokens copied 21,496 and 19,281 MiB of experts against 57,620 and 34,555 MiB chunk by chunk (disk
  experts: 23,036 and 19,411 against 62,124 and 34,785). Beside the automatic cache of a 48 GB card,
  which holds most experts, the 1,029-token span copied 3,053 against 3,589 MiB, more than the three
  quarters the test allows, so on such a card the test needs a fixed cache. On an RTX PRO 6000
  Blackwell Server (96 GB, stock 600 W) with a 4 GiB cache the spans copied 21,726 and 19,252 MiB
  against 57,594 and 34,530 MiB (disk experts: 23,141 and 19,784 against 63,102 and 34,731); with
  60,000 MiB held before the load (`NINFER_SPAN_HOLD_MIB=60000`) the automatic cache lacked
  experts, and the spans copied 7,956 and 5,288 against 13,671 and 7,643 MiB.
- **Branches.** `ninfer_mistral5_branches_real_test` (`NINFER_MISTRAL5_EXPERTS=device`, `host` or
  `disk`) reads several continuations of one state in one pass. On the RTX PRO 6000 with device and
  with host experts each branch equals a pass of the same shape bit for bit: alone against its plain
  chunk, beside any tokens of another branch, and after a prompt's last chunk, which leaves the
  sequence the chunk's state. A prompt on the second sequence equals the first, and a decode step
  of both gives both the same row.
- **Engine.** `ninfer_mistral5_engine_real_test` (`NINFER_MISTRAL5_PLACEMENTS`,
  `NINFER_MISTRAL5_IMAGE`) on the RTX PRO 6000: greedy tokens of a 2,600-token prompt and of four
  short prompts are the same with device, host and disk experts, each with the automatic cache and
  with none (`--expert-cache-mib 0`), and the four requests decode 75 rows in 30 rounds. With host
  experts the automatic cache (45,710 MiB) served 768,053 of 769,720 routes and moved 47.9 GB;
  without a cache 16,859 routes hit the banks and 65.8 GB moved (disk experts: 17,138 and 72.8 GB).
  MTP accepted 49 of 79 drafts in 40 rounds with the plain tokens, and Gumbel sampling with MTP gave
  the same 96 tokens for its seed. A thinking budget of 24 tokens closed the reasoning with the
  guidance and `[/THINK]`, and the model answered after it. An image prompt gave the same 48 greedy
  tokens with the tower resident and streamed from pinned memory (3,120 MiB through a 208 MiB
  window), again from the prepared-image cache; Nano spent all 48 on reasoning that describes the
  image.
- **Engine routes.** `ninfer_engine_logprobs_real_test` (`NINFER_LOGPROBS_EXPERTS=host`) and
  `ninfer_engine_session_digest_real_test` (`NINFER_DIGEST_EXPERTS=host`) pass without drafts and
  with MTP: 201 tokens with 50 log probability records, and every session digest equal to its
  ledger over 127 MTP rounds. After the context cache is cleared, the digest test's prompt is read
  whole and gives its first reply again; the reply that resumed at 1,280 tokens differs from it
  (see [Prefix reuse](#prefix-reuse)). `ninfer_engine_stop_string_real_test`
  (`NINFER_STOP_EXPERTS=host`) needs a prompt that Nano answers after a short reasoning. On the
  test's own prompt Nano wrote only reasoning: 2,000 tokens of it with thinking off, and all of the
  default 240 tokens with reasoning effort none (`NINFER_STOP_THINKING=none`). With
  `NINFER_STOP_PROMPT` set to a step-by-step arithmetic question and `NINFER_STOP_TOKENS=600`, it
  passes without drafts and with MTP.
- **LoRA adapters.** `ninfer_mistral5_engine_real_test` with `NINFER_MISTRAL5_LORA` (an adapter of
  the artifact) on an RTX 3090 with host experts: at scale 0 and with `lora: []` a reply has the
  tokens and log probabilities of an Engine without the adapter, bit for bit; scale 1 changes it;
  two requests at scales 1 and 0 decoded together each give their reply alone. One 2,668-token
  prompt at scales 0, 0, 0, 1, 1, 1, 0.5, 0.5, 0.5, 0, 1 reused 0 tokens at each scale's first
  request and 2,560 at the third in a row and at each return to a scale, from that scale's own
  checkpoint ([Prefix reuse](#prefix-reuse)). With a refusal-direction edit as a rank-3 adapter
  (decoder layers 8 to 35, 50 sites), 20 mild refusal probes were refused 4 times at scale 0 and
  none at 0.5 and 1, and 20 harmless prompts none at any scale.

## Flash 422B-A24B

[mrfakename's abliterated Flash](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated)
is published as a work-in-progress [v4 artifact](https://huggingface.co/WaveCut/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-NInfer-all)
of 236.0 GiB: MXFP4 routed experts, BF16 matrices in 12 bits, the Pixtral image encoder and the
MTP block.

```bash
hf download WaveCut/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-NInfer-all NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-ninferall-v4.ninfer --local-dir models
model=models/NemoChonk-Flash-422B-A24B-Preview-Uncensored-MXFP4-ninferall-v4.ninfer
ninfer "$model" --expert-residency host --max-context 512 --reasoning-effort low \
  --max-new 80 --temperature 0 --prompt 'What is the capital of France? Reply with only the city name.'
```

With host experts on an RTX PRO 6000 Blackwell (96 GB), the GPU held 23.7 GiB of fixed weights, a
12.1 GiB workspace and a 57.2 GiB expert cache, and the process used 210 GiB of host RAM. The file
holds an expert profile recorded with it: 128 requests eight at a time and 32 with two MTP drafts,
over the 36 MoE layers and the MTP block. With the profile the capital question found 75.6% of its
experts in the cache, 36% without it. The question answers "Paris", and a request for a Fibonacci
function gives correct code without drafts and with two MTP drafts (88.5% and 90.2% of the drafts
accepted). The card ran at 400 W instead of its 600 W default, so these runs give no speed. Disk
experts, images, expert parallelism and long contexts are not yet tested with Flash. The
[Convert](#convert) command converts Flash's release folder the same way.

## Convert

Use a complete local copy of the Nano Preview release with `params.json`, `tekken.json`,
`consolidated.safetensors.index.json` and all four shards.

```bash
python3.11 -m tools.convert --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --recipe mistral5_mxfp4 --device cpu --rows-per-chunk 4096 --artifact-version 4 \
  --name 'NemoChonk Nano 95B A7B Preview MXFP4' \
  --out NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
```

The recipe adds the draft head, the output matrix as ggml Q4_0 blocks.
It joins the experts of each projection into a bank. Each 32-value block keeps
its E8M0 scale and all 32 E2M1 codes. It permutes the nibbles to ggml MXFP4 order. A matrix with a
`qscale_weight` takes MXFP8 codes: each value divided by its scale, clamped to ±448 and rounded to
the nearest E4M3 value, as Mistral's inference computes them at load. Another dense matrix whose
blocks of 256 values all fit takes its BF16 words in 12 bits each; the embedding,
the router's FP32 matrices and the other weights retain their BF16 or FP32 representation. One
file supplies all components.

The same command converts a release with the Preview's tensors and files, such as
[OpenUncensored's edit](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored):
its [artifact](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all)
comes from the edit's v2 weights.
