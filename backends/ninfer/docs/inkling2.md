# Inkling 2 Mini

NInfer-all runs Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(`Inkling2LoopForConditionalGeneration`; its text component `Inkling2ForCausalLM`), a looped
mixture-of-experts model of 26.4B parameters with 3.4B active per token (5.4B with its three
passes), from a llama.cpp GGUF: Unsloth's
[UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (or its UD-IQ1_M, UD-Q2_K_XL,
UD-Q3_K_XL and UD-Q8_K_XL), IsValorum's
[APEX-I MiniPlus](https://huggingface.co/IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF),
ISTA-DASLab's [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) IQ2_S and
IQ3_S or another quantization of the release, with the release's vision tower (BF16 or Q8_0) and DSpark
drafter, and fine-tunes of the release such as [Tess 4.5](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#tess-45). It is the engine's first looped
transformer and its own model family: its own executor (`src/models/inkling2`) and Engine core
(`src/runtime/engine/inkling2_core`), sharing the Qwen3.5 frontend in an Inkling dialect for
tokenization, the chat template, output parsing and the serving protocols.

| Reference | Use this page to |
|---|---|
| [GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini) | Compare short and long prompts with and without DSpark. |
| [Inkling 2 results](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html) | Compare measured rates, quality and numerical checks. |

Use the [OpenUncensored GGUF](https://huggingface.co/WaveCut/Inkling-2-Mini-OpenUncensored-LoRA-NInfer-all) with an unedited Inkling 2 Mini base for [per-request control](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters).

## What runs

- **The model.** 24 stored layers of width 2304 run as 48 visits: the prelude (layers 0-5), the
  core (layers 6-17) three times with the same weights, then the coda (layers 18-23). Every visit
  has its own keys, values and convolution history (`--loop-kv` shares the core's keys and values
  between its passes, [shared loop KV](#shared-loop-kv); `--loop-cd-omega` guides the last pass,
  [LoopCD-Hidden](#loopcd-hidden), or with `--loop-cd-mode` the logits against a second run of the
  coda, [LoopCD-Logits](#loopcd-logits)). Attention has no rotation: 24 query heads over
  8 key/value heads of width 128, a 16-wide relative feature per query head that scores a learned
  table of 1,024 distances, a sink logit per query and head, Q and K clipped to an L2 norm, V
  RMS-normed, causal 4-tap convolutions over K, V and both residual updates (dynamic per-head taps
  over K and V in the full-attention layers), and a sigmoid gate over the heads. Layers 5, 11, 17
  and 23 attend over every position and scale Q and the relative feature with the log of the
  position; the others attend over a window of 1,024 positions. Each layer reads its inputs through
  a depth attention over the residual blocks of 6 layers (up to 8 states, up to 4 queries), and a
  core layer's second and third passes take messages from the pass before through rank-64
  controllers. Each layer routes a token to 8 of 128 experts (width 1152) by sigmoid score plus a
  selection bias and runs SiTU, a capped gate, over each expert's [gate; up] rows; there is no
  shared expert. The head scores 200,058 of its 201,024 rows, soft-capped at 30.
- **The weights stay the GGUF's blocks.** Every matrix keeps its ggml format, imported row for row
  without requantization: in UD-IQ4_XS the routed experts are NVFP4 in 20 of the 24 layers (Q5_K,
  Q4_K or IQ4_XS [gate; up] banks and Q5_0 or IQ4_NL down banks in the other 4), attention Q8_0
  (Q6_K or Q5_K in 7 layers' projections), the token table Q8_0 and the head Q6_K. In MiniPlus the
  [gate; up] banks are IQ3_XXS or IQ3_S and the down banks Q5_0 or IQ4_NL, attention Q4_K (Q6_K
  output projections in 4 layers, Q8_0 gates), the token table Q4_K and the head Q6_K. The router,
  convolutions, distance tables, mixing queries, controllers, norms and expert scales are FP32;
  MiniPlus stores its sink and dynamic-tap projections in Q8_0, which the converter decodes to FP32
  exactly; it decodes such a vector from any other ggml block format as well (some GGUFs store
  Q4_K).
  Vector kernels multiply up to eight tokens (and the routed experts of decode and verification
  calls of 9 to 64 of host or disk experts the device cache does not hold entirely, while the CPU
  computes a share of the misses, the default, otherwise where they are no slower), integer
  matrix kernels the prompt chunks and other wider calls, the FP32 products of the sinks, taps,
  router and controllers past eight tokens in tiles whose k splits over enough slices to fill the
  card (FP32 sums of each slice, then of the slices in order; the controllers' down products scale
  their inputs' rows as they load them instead of writing the normed rows first), the expert
  products the routed experts only; a layer's query, gate, relative, key and value products of one
  format share vector launches ([GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)). The NVFP4 experts' matrix
  kernel stages its tiles through `cp.async` where the card's
  [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated) takes it: a 20,430-token prompt
  prefilled at 3.07-3.08k instead of 2.96-2.97k tokens/s on an RTX 3090, 4.61-4.62k instead of
  4.31-4.33k on an RTX PRO 4500 Blackwell and 6.81-6.82k instead of 6.43k on an RTX 4090. On a
  card that runs the 120a code, that kernel takes NVFP4 activations on the FP4 tensor cores
  ([NVFP4 activations](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)): on an RTX 5090, UD-IQ4_XS prefilled a 12K-token prompt
  at 11.3k instead of 9.96-9.97k tokens/s with the same 32 greedy tokens, and scores a mean NLL of
  1.860303 instead of `q8_1`'s 1.858679 over the first 40,000 bytes of WikiText (`--kv-dtype
  bf16`, 9,718 tokens); `--nvfp4-w4a8-int` keeps `q8_1`. A GGUF's BF16 matrices keep their words: UD-Q8_K_XL stores
  attention, the token table, the head and layers 20-23's expert banks in BF16. Every value of
  those banks is an MXFP8 value, so the converter stores them as `mxfp8` rows (E4M3 codes, one
  E8M0 scale per 32 values), the same values in 33/64 of the bytes. A model whose attention
  output, experts or head is BF16 or MXFP8 runs every call on BF16 rows: Linear's A16 route
  multiplies the BF16 matrices into FP32, `ops::bf16_expert_rows` and `ops::mxfp8_expert_rows`
  the BF16 or MXFP8 experts (FP32 sums of each expert's pairs, the same bits from either form: on
  CUDA cores, and on sm_80 and newer cards on tensor cores from 1,024 pairs a call, or where the
  [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated) names `mma`), and the integer matrix
  kernels the GGUF matrices at every width. BF16 query, gate, relative, key or value projections
  beside GGUF matrices elsewhere (the GSQ-RCO releases' relative projections) leave the other
  products their q8_1 form: a call of up to eight tokens writes its BF16 rows beside its q8_1 rows,
  and Linear's A16 route multiplies those projections. The token table is read a row at a time,
  so its format (BF16 in the GSQ-RCO releases) does not change the calls' form.
- **The looped state.** A decode or verification call of at most 16 rows spreads each depth mix
  and residual update over one-warp blocks of 128 channels instead of one block per row. Each warp
  keeps its sums, and every reader adds them in the order the one-block kernel adds its warps', so
  the values are the same bits. A controller's nine products run in two launches, and the route
  kernel also groups the pairs by expert for the expert kernels and zeroes the sums the vector
  expert products add into. A layer's query and key/value epilogues share one launch, and SiTU
  writes the down products' q8_1 input itself, the bytes the quantizer would write. These kernels
  took decode on an RTX 3090 from 88.9 to 111.4 tok/s with the same tokens
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#measurements)); the shared launches then added 1.9% without drafts on an RTX
  PRO 4500 Blackwell (126.6 to 129.0 tok/s) and 2.2% on an RTX 4090 (139.4-139.9 to 142.8-142.9
  tok/s), and 1.1-1.4% with DSpark, again with the same tokens. The route kernel ranks each
  expert among the candidates of its block's warps, each warp's best eight, as Flint's router does
  ([Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#what-runs)): greedy decode without drafts went from 224.0-224.4 to 224.9-225.0
  tok/s on an RTX 5090 and from 99.8-99.9 to 100.1 on an RTX A5000, both orders, with the same
  tokens.
- **Verification experts.** The routed experts of a call of two to eight tokens run in [even
  shares](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) of their rows. Greedy decode with DSpark, 14 prompts of up to 400 tokens on an
  RTX 3090 (`mxfp8` KV, December 8, 2026), went from 116.3 to 125.1 tok/s. Without drafts the same builds decoded at
  108.6 and 108.5 tok/s. On the RTX 5090 the same comparison gave 264.4 and 264.7 tok/s with
  DSpark and 241.1 and 241.2 without drafts. The reasoning and answer bytes matched on every prompt
  in each comparison. Their `NVFP4` down products, and those of one token, read their rows through
  a [shared-memory ring](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products) on sm_80 and newer: on an RTX 3090 (`mxfp8` KV, a
  2,825-token prompt and 256 greedy tokens, December 12, 2026) decode went from 118.2 to 119.4
  tok/s without drafts and from 169.3 to 170.2 with DSpark, with the same tokens.
- **A prompt chunk's MoE update.** A row's residual update convolves its routed-expert output with
  the three rows before it, which in a prompt chunk are rows of the same call. The chunk forms each
  row's weighted sum of its pairs once, in pair order from zero as the update would, in the place
  of its first pair, and the update reads that sum at each tap: the same bits as summing at every
  tap. An 11,722-token prompt prefilled in 3,688-3,751 ms instead of 3,753-3,819 ms on an A40
  (four runs each), with the same total NLL over 9,718 tokens of wikitext to the last digit and the
  same answers at C=1.
- **Expert read-ahead.** With the experts on the GPU, a decode call of one row guesses each
  visit's experts one visit early: on a side stream, the next visit's router scores the current
  visit's MoE input, and the next visit reads its likeliest experts' rows into L2 while its
  attention runs. A card reads as many experts as a quarter of its L2 holds (at most 16, none
  below two): four on an RTX 4090, five on an RTX 5090; an RTX 3090's 6 MiB holds none. The reads
  change no value. Greedy decode without drafts went from 144.6 to 147.3-147.6 tok/s on an RTX 4090
  and from 207.5 to 217.5 on an RTX 5090, with the same tokens. Calls of several rows (DSpark's
  verifications, concurrent requests) read none: two guesses a row or fewer slowed DSpark decode on
  the RTX 4090 from 175.6-178.4 to 171.4-171.9 tok/s.
- **Weight read-ahead.** With the experts on one GPU, a narrow decode or verification call also
  reads each visit's weights into L2 ahead of the kernels that take them, on two lanes beside the
  call's stream ([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): at a visit's start its
  layer's output projection and router, then the next visit's query, key and value rows. A launch
  holds what the L2 cache has left beside the experts the call's rows route and guess: nothing
  where the visit's own rows do not fit, and the next visit's rows only where they fit whole. With
  UD-IQ4_XS (experts of 4.3 MiB, eight a row, a visit's own rows 8.3 MiB and the next visit's 20.0)
  a one-row call reads its own rows on an RTX 4090 (72 MiB of L2) and the next visit's too on an
  RTX 5090 (96 MiB), a two-row call its own rows on the RTX 5090 only, and a wider call nothing; a
  card whose L2 cache is under 16 MiB launches none. The reads change no value. Greedy decode, the
  two turns of a chat, the same tokens in every pair (2026-12-07, each card at its default power
  limit):

  | Card | Drafts | Before | Now |
  |---|---|---:|---:|
  | RTX 5090 | none | 232.9 / 231.1 | 243.4 / 240.8 |
  |  | DSpark | 339.6 / 323.8 | 340.3 / 324.4 |
  | RTX 4090 | none | 152.6 / 151.2 | 155.4 / 153.9 |
  |  | DSpark | 233.3 / 222.0 | 233.4 / 222.1 |

  1, 2, 4 and 8 requests without drafts ran 233.3, 342.3, 497.2 and 697.3 tok/s before and 243.5,
  345.2, 499.4 and 696.2 now on the RTX 5090, and 152.5, 229.1, 329.4 and 465.4 before and 154.9,
  229.6, 330.1 and 466.1 now on the RTX 4090. One request gained in each KV format on the RTX
  5090: `mxfp8` 232.9 to 243.3 tok/s, `int8` 232.5 to 242.9, `rk8v4` 232.1 to 242.5, `rk4v4` 231.3
  to 240.8, `fp16` 233.0 to 243.5; and on the RTX 4090: `mxfp8` 152.5 to 155.4, `int8` 152.4 to
  155.3, `rk8v4` 152.3 to 155.0, `rk4v4` 152.2 to 155.0, `fp16` 152.6 to 155.6. With the next
  visit's rows beside a one-row call's own, the RTX 4090 ran 151.1 / 149.0 tok/s without drafts.
- **Dependent launches.** On sm_90 and newer cards the decode graph launches each kernel as a
  programmatic dependent of the one before it, and the short kernels release it once they are
  resident ([programmatic dependent launch](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html#programmatic-dependent-launch)).
  Greedy decode without drafts went from 199.4 to 216.0 tok/s on an RTX 5090 with the same tokens.
- **Long contexts.** A prompt chunk of a full-attention visit first computes, on tensor cores, its
  rows' attention over the keys at least 1,024 positions (the relative table's extent) before every
  row of a group of 32: F16 queries and probabilities, keys and values as stored (a plane format's
  chunks decoded to F16), FP32 scores, softmax and sums. A block holds two groups, one block a
  multiprocessor: the groups share each tile's loads and decoding, and each computes only the keys
  of its own far field, so a row's bits do not depend on the other group; on Volta a call with
  fewer such blocks than multiprocessors (a 256-row scoring call) runs one group a block, two
  blocks a multiprocessor. A plane's next tile waits in registers as its stored bits and is decoded
  as it enters shared memory, so its loads overlap the current tile's products. Every visit's
  prompt chunk then reads the nearer keys on tensor cores too (a full visit's rows starting from
  that state, a sliding-window visit's over its window), 32 rows to a block: each query enters the
  products as an F16 value and its remainder times 2^12, and the relative bias comes from products
  of the rows' relative features and the table rows of the distances a 32-key tile spans, split the
  same way (a sum of FP32 products for each score where a chunk's positions are not consecutive, as
  with branches), with FP32 masks, softmax and sums and F16 probabilities. A full visit's decode and
  verification rows also run on tensor cores: four warps read a split's 16-key tiles in turn, keys
  and values decoded from their stored format straight into the products' operands, and each query
  and probability enters them as an F16 value and its remainder times 2^12 (about 22 significant
  bits), with FP32 scores, softmax and sums. A row's keys split into about two blocks a
  multiprocessor (at most 512, each at least 64 keys), the same split for every row of every call;
  a verification call's rows of one sequence go up to four to a block, two to each set of four
  warps, which read each key tile once for them, and each row reads the tiles of its own split.
  A sliding-window visit's decode and verification rows run on the same kernel, one row a block,
  and split the window into as many parts as fill one wave of the GPU with one row's blocks, at
  most 12 (10 on an RTX 3060), the same for every row of every call. Every product and sum the kernel rounds is an explicit operation, so the compiler cannot fuse a
  block's second row differently from a decode row: a verification row computes the bits a decode
  step computes. Volta, whose tensor-core products are emulated, keeps the SIMT kernels for decode
  rows (about 32 blocks a multiprocessor) and for the near field of prompt chunks. On an RTX 3090 a
  114,754-token prompt prefills at 2.13k tok/s instead of 1.44k with the near field on the SIMT
  kernel and the far field one block a multiprocessor, and at 2.30k instead of 2.20k on another RTX
  3090 with two groups to a far-field block; after 114,754 tokens decode runs at 86.1 tok/s instead
  of 68.6 with the SIMT decode kernel ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#long-contexts)).
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2048
  tokens, prefix reuse across turns and requests with host-memory images
  ([below](#prefix-reuse)), branched reads for [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions) and
  reranking (the prompt opens the answer's text block, so the token read is the answer's: the
  documented ticket's three questions answer at confidences of 0.996 to 1.0), streaming, stop
  strings, causal scoring (`ninfer-perplexity`), and the model's tool calls: a block whose header
  names the function and whose JSON body (`<|content_invoke_tool_json|>{"name":...,"args":{...}}`)
  becomes an OpenAI tool call. A body the model closes with `<|end_message|>` while it lacks only
  the closing braces or brackets after its last whole value is read with them appended (the
  request log counts it as a recovered call); a body that ends inside a value, or that the output
  limit cuts off, returns as text. With
  `--structured-output`, a response format and strict tool arguments hold under their grammars: a
  strict call's JSON names a declared function with its arguments under the tool's schema, and
  beside a response format the turn's call blocks come before the text block that holds the
  response, or the turn holds calls and no text block ([serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)).
- **Reasoning.** The model writes every block header itself and decides whether it reasons; the
  reasoning block arrives as `reasoning_content`. The chat template states a thinking effort level
  in a system block: `reasoning_effort` `none`, `minimal`, `low`, `medium`, `high` or `xhigh` (0,
  0.1, 0.2, 0.7, 0.9, 0.99; `high` without one). `enable_thinking: false` sets `none`, the
  model's own lowest level, which the release notes do not fully disable reasoning. A thinking
  budget (`--thinking-budget`, `--default-thinking-budget`, a request's) counts the tokens of the
  thinking blocks the model opens, at `none` too (which a forced tool call also sets); once
  reached, the engine closes the open block with Qwen's early-close guidance and `<|end_message|>`,
  masks `<|content_thinking|>` for the rest of the response and decodes it without drafts.
  `--reasoning-loop conclude` closes it the same way ([Serving](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)).
- **Sampling defaults.** The release's: temperature 1.0 (top-k 64, the candidates the sampler
  keeps).
- **Speculative decoding.** The release's DSpark drafter (the artifact's `dspark` component,
  `--spec dspark`) proposes a block of up to 7 drafts from the target's tapped hidden states: three
  non-causal blocks over the anchor and mask rows, then a recurrent Markov head of rank 256 that
  corrects the target head's logits draft by draft through an output table that llama.cpp's
  converter folded with the release's BF16 head. The head scores only each row's 16,384 candidates,
  its largest head logits by their BF16 truncation (the lowest ids among those equal to the
  16,384th), as vLLM's top-k Markov sampling does when a drafter's config asks for it; a draft is
  the best candidate (with `--gumbel-sampling`, a sampled request's draw among the candidates under
  the target's keyed noise, [coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)) and its probability is
  taken over the candidates. The Markov embedding, of which a step reads its predecessor's row,
  stays in pinned host memory that the GPU reads (98 MiB less device memory); the output table,
  which a step reads for every candidate, stays on the GPU. Without `--spec`, an artifact
  that carries the drafter drafts with it while the Engine serves one request at a time: 3 drafts a
  round, the round's width adapting from 1 to 3 by how far the drafts survive and how long the
  rounds take (`--adaptive-mtp`), each proposal ending after its first draft at or below probability
  0.5 (`--draft-min-p`); the request decodes plainly while its timed rounds commit tokens slower
  than plain steps do, trying the other mode every 64 steps
  ([Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)). The target keeps a draft only while it equals the token
  it draws itself, so the output is plain decoding's. Context lookup (`--lookup-ngram`, up to
  `--lookup-draft-tokens` drafts, 3 by default, at most 7) also drafts, and so does a [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter trained
  for this model (`--spec dspine --draft-model PATH`; none is published), which taps the visits'
  states; with a random drafter of this geometry the text equals plain decoding's, greedy and
  sampled. incoai's [DFlash2 drafter](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#inkling-2) (an artifact's optional
  `dflash2` component, `--spec dflash2`, 7 drafts unless `--draft-tokens` sets 1 to 6) drafts
  the same way for one request, with `--adaptive-mtp` and `--draft-min-p` too: five
  sliding-window layers over the anchor and 7 masks, from the same taps, then the target's head
  and a conditional selector over each row's 16 best tokens (with `--gumbel-sampling`, a sampled
  request's draw among those the request's top-k, top-p and min-p keep, under the target's keyed
  noise). It sees the last 2,048 positions only. Its drafts survive further than DSpark's in greedy answers that draw on those, and it
  loses to DSpark at temperature 1 and on answers that copy older text, so the default stays
  DSpark; the published artifacts carry it ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#dflash2)).
- **Images.** The release's vision tower (the artifact's `vision` component, `--vision`): a ViT
  with a class row, learned position rows resized to each image and 2D-rotated heads, then 2 x 2
  patch merging and a two-layer projector, up to 4,096 positions an image (fewer with
  `--vision-max-merged`). Its matrices are BF16 or, from a Q8_0 mmproj, the GGUF's blocks, which
  the tower decodes to BF16 rows before each product; cuBLAS multiplies BF16 inputs into FP32
  results either way. The attention runs in the dense flash kernel without a score matrix: on an
  RTX 3090 a 1,280x960 image took 0.13 s, against 0.26 s with cuBLAS products around a separate
  softmax. The matrices stay on the GPU or, with host or disk experts
  (`--vision-residency overlay`), in pinned host memory through two device slots.
  The GPU reuses the input patch buffer for the encoded rows once the first projection has read
  the patches.
- **Expert residency.** The routed experts stay on the GPU, in pinned host memory or in the
  artifact's files, with a device cache and a CPU share of decode misses
  ([below](#expert-residency)). Several GPUs divide the routed experts on the devices (`--devices
  0,1 --tensor-parallel`, [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)),
  and DSpark drafts there by default too ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#measurements)).

Not built for this family: MTP, DFlash, n-gram copy drafts and their archive, `--draft-confidence`,
rotation scaling (the attention has no rotation), video, pipeline stages, and of
the context cache the shared paged KV pool; the server refuses their options at startup ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)). Of the
`--kv-dtype` formats, all but `bf16p` are built ([KV cache](#kv-cache)): its packing keeps BF16
values, and the cache holds F16 ones. DSpark drafts for one request at a
time; with several requests decoding, each decodes a token a step.

## Converting

The converter reads the weights from the GGUFs and the tokenizer, chat template and generation
config from the Hugging Face release:

```bash
mkdir -p models/inkling2/hf
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do
  curl -fsSL -o models/inkling2/hf/$f https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/$f
done
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ4_XS.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf --local-dir models/inkling2
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf --local-dir models/inkling2

python -m tools.convert --model models/inkling2/hf --recipe inkling2_gguf \
  --source gguf=models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --source vision=models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --source dspark=models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf \
  --components text,vision,dspark --name Inkling-2-Mini-UD-IQ4_XS \
  --out models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --device cpu
```

The conversion writes one 16,595,277,824-byte (15.5 GiB) `.ninfer` file of 1,185 objects: the text
model, the vision tower (Q8_0 matrices) and the DSpark drafter (Q8_0, its Markov embedding BF16 as
the GGUF stores it, and its Markov output table BF16; a drafter GGUF with table values that BF16
does not hold is refused). With Unsloth's `mmproj-BF16.gguf` as the `vision` source the tower keeps
BF16 matrices and the file is 295,895,040 bytes larger. A BF16 drafter GGUF (ISTA-DASLab's
`dspark-Inkling-2-Mini-BF16.gguf`) keeps BF16 matrices too, and the drafter then runs on BF16
rows: on an RTX 4090 with the GSQ-RCO IQ2_S model and 7 drafts it generated the same tokens as the
Q8_0 drafter and as `--spec none` for three greedy 200-token answers, accepted 22.4% of its drafts
against the Q8_0 drafter's 23.2%, and decoded 2-4% slower. Unsloth's repository holds each
quantization in two layouts: llama.cpp's `inkling2_loop` (24 blocks), the root files since
2026-11-23, and the earlier `inkling2` (48 unrolled blocks in its metadata), now
`Old_Support/*.gguf_file`. Both convert to the same artifact: from UD-IQ4_XS the two payloads are
equal byte for byte, and the headers differ only in the recorded source path and the random artifact
id. The drafter is llama.cpp's mainline layout, Unsloth's root `dspark-Inkling-2-Mini-Q8_0.gguf`:
per-block feature mixtures, context norms and the Markov output folded with the head. The earlier
drafter layout (`dspark-Inkling-2-Mini-Q8_0_Old.gguf`, with `dspark_fuse` and the unfolded output)
is refused, and the Engine refuses an artifact converted from it; convert again or download the
current artifact (`--spec none` runs such an artifact without the drafter).

IsValorum's APEX-I MiniPlus V2.1 converts the same way with its own Q8_0 mmproj and Unsloth's
drafter, which its repository does not carry:

```bash
hf download IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF \
  Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf mmproj-Inkling-2-Mini-Q8_0.gguf \
  --local-dir models/inkling2/apex

python -m tools.convert --model models/inkling2/hf --recipe inkling2_gguf \
  --source gguf=models/inkling2/apex/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf \
  --source vision=models/inkling2/apex/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --source dspark=models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf \
  --components text,vision,dspark --name Inkling-2-Mini-APEX-I-MiniPlus-V2.1 \
  --out models/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer --device cpu
```

It writes 13,840,832,768 bytes (12.9 GiB) of 1,173 objects. Each conversion took 21 or 22 seconds
on a rented RTX 3090 host's container.

Unsloth's UD-IQ1_M, UD-Q2_K_XL and UD-Q3_K_XL convert like UD-IQ4_XS (`--source gguf=` names the
file) to 8,885,967,616, 10,180,728,064 and 14,493,304,576 bytes, in 17 to 21 seconds each on a
rented RTX 3090 host. ISTA-DASLab's GSQ-RCO IQ2_S and IQ3_S convert the same way, their BF16
token table and relative projections kept BF16 ([GSQ-RCO](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#gsq-rco)). UD-Q2_K_XL stores layer 20's down bank in MXFP4, which the expert products
do not take: the converter writes the same values as Q8_0 blocks, each code's doubled value as
the int8 code and 2^(e - 128) as the F16 scale, checking every block against the MXFP4 decode.
UD-Q8_K_XL converts the same way; its BF16 matrices are copied word for word except layers
20-23's expert banks. The converter checks that every value of a layer's two banks is an MXFP8
value and stores both as `mxfp8` rows; a bank with any other value keeps its layer's banks BF16.
With the DFlash2 drafter (below) it wrote 20,471,680,000 bytes in 139 seconds on a rented RTX
3090 host, 3,949,461,504 bytes fewer than with BF16 banks (96 seconds there).

incoai's DFlash2 drafter converts beside the others from the release's folder
(`config.json` and `model.safetensors`, BF16):

```bash
hf download incoai/Inkling-2-Mini-DFlash2 config.json model.safetensors \
  --local-dir models/inkling2/dflash2

python -m tools.convert --model models/inkling2/hf --recipe inkling2_gguf \
  --source gguf=models/inkling2/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --source vision=models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --source dspark=models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf \
  --source dflash2=models/inkling2/dflash2 \
  --components text,vision,dspark,dflash2 --name Inkling-2-Mini-UD-IQ4_XS \
  --out models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --device cpu
```

It writes 17,230,821,888 bytes of 1,266 objects, 635,544,064 bytes and 81 objects more than
without the drafter (its projections are quantized to Q8_G32 rows on the CPU), in 25 seconds on a
rented RTX 3090 host with a Threadripper 3960X and 185 on one with an EPYC 7R32 share. Every other
object keeps its bytes: the six published artifacts, converted this way with the drafter on
November 24 in 18 to 29 seconds each, equal the files without it object for object apart from the
81 new ones (45 BF16, 36 Q8_G32). They are 9,521,507,584 bytes (UD-IQ1_M), 10,816,268,032
(UD-Q2_K_XL), 14,476,376,832 (APEX-I MiniPlus V2.1), 15,128,844,544 (UD-Q3_K_XL), 17,230,821,888
(UD-IQ4_XS) and 24,421,141,504 (UD-Q8_K_XL, since November 25 20,471,680,000 with its
MXFP8 banks). The converter checks the release's geometry, taps and
selector settings and refuses a tensor stored other than BF16.

## Running

With one request the server selects DSpark automatically when it fits. To reproduce the
[INT8 KV measurements](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#inkling-2-mini), select `--spec dspark --draft-tokens 3`
or `--spec none` and use the [comparison settings](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#reproduce-the-comparison).

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# A chat server over 64K-token contexts; one request at a time drafts with DSpark.
ninfer-serve models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --model-id inkling-2-mini \
  --max-context 65536

# Four concurrent requests with images.
ninfer-serve models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --model-id inkling-2-mini \
  --max-context 32768 --max-concurrency 4 --vision

# One prompt from the CLI.
ninfer models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --prompt "Write a binary search in Rust."

# Experts in pinned host memory, for a card with less memory than the model needs.
ninfer-serve models/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer --model-id inkling-2-mini \
  --max-context 32768 --expert-residency host
```

With its experts on the GPU the model keeps 14.6 GiB of weights (15.1 GiB with the DSpark drafter).
A sequence of 12,288 tokens takes 418 MiB of MXFP8 keys and values
(16.5 KiB a token in its 8 full-attention visits), sliding-window rings and convolution histories.
At 8,192 tokens with `--spec none`, the CLI planned 15.9 GiB on one RTX 5090,
including 972 MiB of workspace and 352 MiB of sequence storage. With
`--expert-residency host` the GPU keeps 1.57 GiB of weights (2.04 GiB with the drafter), two
whole-layer banks of 1,337 MiB and a cache of as many experts as fit, and the host pins 13.1 GiB
for the routed experts; `disk` reads them from the artifact through the OS page cache.

### Expert workspace

Gate/up and down share one FP32 product buffer. Once gate/up has read
the packed input, the middle operation can reuse its storage for the
down input. Each device does this on its own stream. The output head
runs after the last visit releases its scratch.

The table shows the executor workspace in MiB on the first device
before and after reuse. It excludes expert banks, cache and the second
device's allocations. The test used UD-IQ4_XS, Linux, CUDA 13.4, RTX 5090
cards at 575 W, MXFP8 KV, greedy sampling and 2,048-token prompt chunks.
The first three rows used a 2,602-token prompt, 64 new tokens, 8,192
context and no drafts. The last used 429 input tokens, 32 new tokens
and 4,096 context.

| Placement | Separate buffers | Shared buffers |
|---|---:|---:|
| One GPU | 1,188 | 972 |
| Two GPUs, experts split evenly | 1,224 | 1,008 |
| Host experts, 8,192 MiB cache limit | 2,772 | 2,556 |
| One GPU with DSpark | 1,243 | 1,028 |

All 224 output IDs matched the previous build in the same configurations.
The split differed from one GPU at token five on both builds, consistent
with the [different rounding of expert sums](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#numerical-checks).

One run per row gave prefill rate changes from −0.26% to +0.10%.
Decode changed by −0.09%, −0.06%, −10.58% and −0.39% in table order.
The host run shared the machine with a Flint host run. In isolation,
two runs per build in reference, candidate, candidate, reference order
gave 103.7, 153.7, 151.2 and 154.2 decode tokens/s. All four outputs
matched. The measurements establish a memory saving. They do not
establish a consistent speed change.

## Prefix reuse

With the context cache on (the default), a prompt resumes from a state a sequence or the host store
keeps instead of prefilling those tokens again, as for [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#prefix-reuse): a sequence
keeps its state when its request ends and a checkpoint of its sliding-window rings where the
prompt's last user turn closes; what a sequence holds before another request takes it, and its
state at the end of the prompt's shared prefixes (the leading system messages and tool
declarations, a declared cache boundary), go to images in pinned host memory within
`--host-cache-mib`. Before its first chunk, a prompt can resume from a longer prefix another
request has just stored. Every visit's state belongs to the image: its rings, its full-attention rows and
its convolution histories. A prompt resumes only where a state was kept, not at an arbitrary common
prefix, except on its sequence: a next prompt that departs from what the sequence read after its
last prompt (a reply the template renders otherwise) resumes where it departs, the sequence taken
back there, while its rings and convolution histories still hold that position. A long last message also keeps a state inside it, where a later prompt with the same
document and another question resumes, and the images go to a disk tier, a prefix cache file and
session slot files ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)).

## KV cache

Inkling 2 stores the keys and values of its eight full-attention visits, the part of its cache that
grows with the context, in MXFP8 unless `--kv-dtype` names another format: E4M3 values over one
UE8M0 power-of-two scale per 32 values, the scale the group's largest magnitude over 448 rounded up
to a power of two. This is the KV format the release trained with
([#394](https://github.com/iamwavecut/ninfer-all/issues/394)) and the rule vLLM's Inkling 2 kernels
quantize MXFP8 with; the stored codes and scales equal that rule bit for bit
(`ninfer_inkling2_kv_planes_test`). A token's full-attention K and V take 16.5 KiB instead of F16's
32 KiB. `int8` (int8 codes over one FP16 scale per 64 values, keys and values), `rk8v4` (the same
keys, values as packed int4 over one scale per 32) and `rk4v4` (4-bit Lloyd-Max keys over the same
values) store the same visits unrotated: the K and V come out of their convolutions clipped and
RMS-normed, and rotating the keys as [Flint's](https://iamwavecut.github.io/ninfer-all/docs/flint.html#kv-cache) `rk4v4` does raised the mean NLL
over 67,977 tokens (`rk8v4` 1.784842 against 1.784735, `rk4v4` 1.785690 against 1.785611). So do
`fp8` (E4M3 keys and values over one FP16 scale a row, 16.25 KiB a token), `k8v4` (those E4M3 keys
over NVFP4 values: E2M1 codes over an E4M3 scale per 16, 12.6 KiB), `nvfp4` (NVFP4 keys and values,
9 KiB), `rk4v4-e8` (E8-lattice INT4 keys over the int4 values, 8.75 KiB) and `rk2v4-e8` (E8
root-code keys, 2 bits a value, over the same values, 6.75 KiB), their keys unrotated too. Whatever
the format, the windowed visits' rings of 1,024 positions, the convolution histories and a DSpark
drafter's caches stay F16: rounding the rings to MXFP8 as well raised the mean NLL (+0.029% over
67,977 tokens and +0.091% over 9,718, against +0.024% and +0.015% for the full visits alone) and
saves no memory, since a ring does not grow with the context.

| `--kv-dtype` | A token | KV of one sequence at 4,096 / 40,960 tokens | Mean NLL, 9,718 tokens | Mean NLL, 67,977 tokens | 30K prompt: prefill, then decode |
|---|---:|---:|---:|---:|---:|
| `bf16` or `fp16` (F16) | 32 KiB | 352 / 1,708 MiB | 1.858657 | 1.784503 | 1.28k, 83.1 tok/s |
| `mxfp8` (default) | 16.5 KiB | 286 / 1,084 MiB | 1.858934 (+0.015%) | 1.784935 (+0.024%) | 1.25k, 80.4 tok/s |
| `int8` | 16.5 KiB | 286 / 1,084 MiB | 1.858933 (+0.015%) | 1.784764 (+0.015%) | 1.26k, 80.4 tok/s |
| `rk8v4` | 12.75 KiB | 270 / 933 MiB | 1.858810 (+0.008%) | 1.784735 (+0.013%) | 1.25k, 80.2 tok/s |
| `rk4v4` | 8.75 KiB | 253 / 772 MiB | 1.859427 (+0.041%) | 1.785611 (+0.062%) | 1.25k, 79.9 tok/s |

UD-IQ4_XS on an RTX 3090 (350 W, PCIe 4.0 x16), a CUDA 13.4.3 build for `75;80;86;89;120a`,
November 22, 2026. The NLL columns score the first 40,000 bytes and all 277,332 bytes of the
WikiText file `00.txt` in 4,096-token windows at a 2,048-token stride; this build's F16 value on the
40,000 bytes differs from the 1.859871 a CUDA 12.8 build measured ([below](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#smaller-quantizations)),
so each format is compared with the F16 run of the same build. Speed: one server per format with
`--spec none`, one run each; a 5K prompt prefilled at 2.10-2.11k tok/s and then decoded 100.2-101.4
tok/s in all five. On this text `rk8v4` raised the NLL less than MXFP8 in a smaller cache, and
`int8` no more than MXFP8 in the same 16.5 KiB; MXFP8 stays the default because the release
trained with it.

On an RTX 5090 the formats prefill a 4,971-token prompt at F16's rate and decode it up to 1% faster;
after 58,668 tokens they decode 7-14% faster than F16 and prefill 2-4% slower. `rk2v4-e8` raises the
mean NLL by 1.8-2.2%, the others by at most 0.20%:

| `--kv-dtype` | KV at 65,536 | Mean NLL, 9,718 tokens | Mean NLL, 67,977 tokens | 4,971-token prompt: prefill, decode | 58,668-token prompt: first token, prefill, decode |
|---|---:|---:|---:|---:|---:|
| `bf16` (F16) | 2,272 MiB | 1.860303 | 1.787104 | 10.9k, 263.3 tok/s | 6.0 s, 9.80k, 197.0 tok/s |
| `mxfp8` (default) | 1,276 MiB | 1.861375 (+0.06%) | 1.787603 (+0.03%) | 10.8k, 265.7 tok/s | 6.3 s, 9.38k, 210.7 tok/s |
| `fp8` | 1,260 MiB | 1.860379 (+0.00%) | 1.787428 (+0.02%) | 10.9k, 263.4 tok/s | 6.1 s, 9.58k, 212.5 tok/s |
| `k8v4` | 1,027 MiB | 1.861363 (+0.06%) | 1.787188 (+0.00%) | 10.9k, 266.0 tok/s | 6.1 s, 9.56k, 218.2 tok/s |
| `nvfp4` | 794 MiB | 1.860531 (+0.01%) | 1.787995 (+0.05%) | 10.9k, 266.1 tok/s | 6.1 s, 9.54k, 224.2 tok/s |
| `rk4v4-e8` | 778 MiB | 1.863614 (+0.18%) | 1.790739 (+0.20%) | 10.9k, 266.2 tok/s | 6.2 s, 9.53k, 223.8 tok/s |
| `rk2v4-e8` | 650 MiB | 1.893942 (+1.81%) | 1.826480 (+2.20%) | 10.9k, 265.1 tok/s | 6.2 s, 9.40k, 220.2 tok/s |

UD-IQ4_XS on an RTX 5090 (575 W), a CUDA 13.4.3 build for `75;80;86;89;120a`, December 19, 2026:
one greedy `ninfer` request per format with `--max-context 65536 --spec none` and 128 new tokens,
and the same WikiText scoring as above, compared with the F16 run of the same build.

### Sealed pages

`--kv-dtype sk4v4`, `sk4v2` and `sk2v2` store the full-attention visits in trellis-coded pages of 64
tokens ([Sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv)), with a
request's first page and its last 64 to 127 tokens before the current one in INT8. The keys enter
the trellis rotated, and the attention turns its queries and its result to match; the relative
position bias is added to each key's score as in the other formats. A token's K and V take 8.9, 6.9
and 4.9 KiB, and a sequence state holds 4 MiB of INT8 rows beside them.

### Shared KV page pool

`ninfer-serve --kv-page-budget N` reserves up to N MiB of device memory for the full-attention
keys, values and scales of all Inkling 2 sequences together. The default, zero, keeps separate
caches; with host or disk experts they grow with the sequences, and sequences whose whole contexts
do not all fit share the room there is ([Shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches)). The other families' pools are in [Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool). Use the pool with a quantized format, MXFP8 (the default), `int8`, `rk8v4`, `rk4v4`, `fp8`,
`nvfp4`, `k8v4`, `rk4v4-e8` or `rk2v4-e8`, or a sealed one, `sk4v4`, `sk4v2` or `sk2v2`. F16 requires separate caches. The pool uses the same quantization and attention arithmetic as the separate caches.

```sh
ninfer-serve Inkling-2-Mini-UD-IQ4_XS.ninfer --max-context 131072 --max-concurrency 8 \
  --kv-dtype rk4v4 --kv-page-budget 1152 --spec none
```

A page group holds 64 positions across all full-attention visits that own a cache. The engine
rounds the budget down to whole groups and limits it to the capacity of the separate caches.
It must fit one complete sequence, including the extra position and alignment. The example
gives eight slots a total of 2,106 groups (134,784 positions). Each request still has a limit
of 131,072 tokens. Window rings, checkpoints, convolution state, execution tables, drafter
caches and workspace take additional memory. With host or disk experts the fixed pool also
takes that memory out of the elastic expert cache at startup.

Before starting a request the engine reserves pages for its prompt, output limit and any
verification rows up to the context bound. Idle prefixes can move to the host prefix store.
If active requests hold too many pages, the next request waits in FIFO order. The usual
[`--pending-timeout-ms`](https://iamwavecut.github.io/ninfer-all/docs/serving.html) applies. A smaller output limit can let more requests
run together. The pool returns unused pages when a request ends and retains the live prefix
for reuse. Moving prefixes and waiting for pages can add latency. A change in the batch can
also change greedy output.

### Shared loop KV

`--loop-kv` chooses which keys and values the three passes of the looped core keep. `per-pass`, the
default, keeps every visit's own, the model's arithmetic. `last-full` keeps only the last pass's for
the core's two full-attention layers, 11 and 17: in a call (a prompt chunk, a decode step, a
verification) the first two passes write their rows at the call's positions into the last pass's
cache and attend over it, so they read the last pass's keys and values for every position before
the call and their own for the call's, and the last pass then writes its rows over theirs. Four of
the eight full-attention visits keep a cache, so a token takes half the bytes in every
`--kv-dtype` (8.25 KiB in MXFP8). `last-all` shares the core's ten sliding-window layers' rings the
same way; this is transformers' `recurrent_kv_cache_mode="last_loop"`
([PR 51161](https://github.com/huggingface/transformers/pull/51161)). The rings do not grow with the
context, so `last-all` saves a fixed 165 MiB a sequence more. The convolution histories stay every
visit's own in both modes. A sequence's image (the context cache's host and disk tiers, the prefix
cache file, slot files) holds the caches the mode keeps, and an image saved in one mode does not load
in another.

Both modes change the model, and it is the transformers mode that changes it most. The first two
passes read keys and values only the last pass computes, and what they read depends on how the
tokens are split into calls: a decoded token reads the last pass's rows of every position before
it, a token in a prompt chunk its own pass's rows of the chunk's earlier tokens. So the perplexity
depends on the scoring calls (`ninfer-perplexity` scores in calls of 256 tokens; for the one-token
column a change to the scorer, not part of the build, scored each token in its own call after a
context prefilled in prompt chunks, as decoding reads), and a reply differs between `--spec none` and DSpark, whose verifications are calls of
several tokens.

| `--loop-kv` | KV of one sequence of 131,072 tokens | Sequences of 131,072 tokens that start | Mean NLL, 9,718 tokens | The same, one token a call | Mean NLL, 67,977 tokens | Mean NLL, 49,478 tokens, 16,384-token windows |
|---|---:|---:|---:|---:|---:|---:|
| `per-pass` (default) | 3,066 MiB | 2 | 1.858381 | 1.860160 | 1.784949 | 1.739055 |
| `last-full` | 2,008 MiB | 5 | 1.874149 (+0.85%) | 1.880513 (+1.09%) | 1.797734 (+0.72%) | 1.754859 (+0.91%) |
| `last-all` | 1,843 MiB | 5 | 1.899762 (+2.23%) | 1.997081 (+7.36%) | 1.824870 (+2.24%) | 1.785669 (+2.68%) |

UD-IQ4_XS on an RTX 4090 (450 W, PCIe 4.0 x16), MXFP8 KV, experts on the GPU, a CUDA 13.4.3 build
for `75;80;86;89;120a`, November 24, 2026. The KV column is the startup's KV line (the
full-attention caches, the rings, the histories and the checkpoints); the sequences column is the
most `ninfer-serve --max-context 131072 --max-concurrency N` starts with on that card (DSpark's
drafter loaded, its default). The NLL columns score the first 40,000 bytes, all 277,332 bytes and
the first 200,000 bytes of WikiText `00.txt`, the first two in 4,096-token windows at a 2,048-token
stride; `per-pass` equals the build before the option bit for bit. With `last-full` the other
formats rise alike on the 40,000 bytes: F16 1.860018 to 1.872789 (+0.69%), `int8` 1.859395 to
1.872493 (+0.70%), `rk8v4` 1.859445 to 1.876169 (+0.90%), `rk4v4` 1.859137 to 1.873246 (+0.76%).

For memory alone a smaller format costs less: `rk4v4` keeps 8.75 KiB a token, about what
`last-full` keeps in MXFP8, for +0.04% against +0.85%; 4 sequences of 131,072 tokens start with it
on the RTX 4090. `last-full` over `rk4v4` halves that again, 4.4 KiB a token: 7 sequences start
(1,511 MiB of KV for one), at +0.76%. Two sequences of the model's whole 262,144-token context start
with either shared mode in MXFP8 and not with `per-pass`.

Speed stays: the modes run the same kernels over fewer caches. One server per mode
(`--max-context 131072`), greedy replies of 256 tokens after prompts of 42, 7,703, 24,828 and
86,848 tokens, two rounds of one run each: with `--spec none` the shared modes prefilled within
-0.2% to +2.1% of `per-pass` (7.04k, 6.55k and 5.05k tok/s at the three long prompts) and decoded
within -3.1% to +1.0% (`per-pass` 127.6 tok/s after 24,828 tokens, `last-all` 123.6 there, the
largest change, -2.4% in the other round). The replies depart from `per-pass`'s after 40 to 114
characters with `last-full` and 9 to 125 with `last-all` (of 690 to 1,139 characters of reasoning
and answer), and with DSpark from their own `--spec none` replies after 60 to 718 and 39 to 306;
they stay on topic, and `per-pass` gives the same reply with DSpark and without. Recall: with the
four codes of `tools/longctx_recall_probe.py`'s prompt (thinking off, greedy), every mode names all
four at 32,409, 64,523 and 126,185 tokens, and gives the same answer again from the context cache
after another request has taken the sequence.

Two other shares were measured by copying rows between the per-pass caches before each call (on
the 40,000 bytes unless named), and not built. The earlier passes reading the middle pass's rows instead
of the last pass's raised the NLL more, to 1.876032 (1.800353 and 1.757383 on the longer texts),
and the first pass's to 1.897353. The first two passes keeping their own rows of the 1,024
positions before a call, beside the last pass's older ones, brought `last-full` to 1.864526
(+0.33%; 1.873125 and 1.871936 with 64 and 256 positions), 1.864576 one token a call (+0.24%),
1.789919 on the 67,977 tokens (+0.28%) and 1.750070 in the 16,384-token windows (+0.63%): the
longer the context, the less the near rows recover, and each earlier visit would need a second
ring in every image, checkpoint and rewind, for a cost on the 40,000 bytes still six to eight
times `rk4v4`'s.

### LoopCD-Hidden

`--loop-cd-omega X` guides the core's last pass away from an earlier one by LoopCD-Hidden
([arXiv:2610.02185](https://arxiv.org/abs/2610.02185), Eq. 2), as mlx-serve's Inkling 2 plugin does
([ddalcu/mlx-serve#1348](https://github.com/ddalcu/mlx-serve/pull/1348)). At the end of layer 17 on
the third pass the current state `h` becomes `h + omega (h - h_ref)` in FP32, and each of the pass's
finished core blocks after its first, which the coda's depth mixes read, becomes
`(1 + omega) s(b) - omega s(b_ref)`, with `s` the mixes' unweighted norm; `h_ref` and `b_ref` are the
states of the same layer on the first pass, or with `--loop-cd-ref prev` the second. The option is
off unless given (the release did not train with it), applies to every request alike, and enters
the context cache's identity; `--loop-passes` is refused, since the release runs its core three
times. It changes the model's output, so the engine warns at startup.

Greedy 200-token answers on an RTX 4090 (UD-IQ4_XS, MXFP8 KV): omega 0 gives the default's bits;
omega 0.3 changes the answer, and gives the same one with and without CUDA Graphs and with DSpark or
`--spec none`. DSpark accepts 2.23 tokens a round at omega 0.3 against the first pass, 2.26 against
the second and 2.06 at omega 2, against 2.41 without LoopCD. Over the first 40,000 bytes of WikiText
`00.txt` (9,718 tokens, 2,048-token windows at a 1,024-token stride) the mean NLL rises from
1.880419 to 1.890585 (+0.54%) at omega 0.3 against the first pass and to 1.893730 (+0.71%) against
the second; LoopCD targets reasoning, which this does not score. Divided over two RTX 3090s
(`--tensor-parallel`) it gives the same answer with DSpark and without.

### LoopCD-Logits

`--loop-cd-mode logits` guides the logits instead, by LoopCD-Logits
([arXiv:2610.02185](https://arxiv.org/abs/2610.02185), Eq. 3): the coda and the head run a second
time from the reference pass's state at the end of layer 17 (the first pass, or with `--loop-cd-ref
prev` the second), and each logit `z` a request can sample becomes `z + omega (z - z_ref)`, computed
in FP32 from the softcapped logits and rounded to BF16 once. `--loop-cd-mode adaptive` (Eq. 4)
weighs each position by `omega (1 - (p1 - p2))`, with `p1` and `p2` the two largest probabilities of
`softmax(z)`, so a confident position keeps its logits. `--loop-cd-omega` gives the weight, in
`adaptive` its largest, and both modes need it. As LoopCD-Hidden, the option is off unless given,
applies to every request alike, enters the context cache's identity and makes the engine warn; it
guides reasoning and control tokens too, where omlx's implementation can leave thinking blocks out
([jundot/omlx#5640](https://github.com/jundot/omlx/pull/5640)).

The second coda keeps keys, values, windowed rings and convolution histories of its own: six more
visits, layers 18-23 again, over every position of every call, prompt chunks included. `z_ref` is
then the logits of the model with its core run once (or twice), as the paper's formula over the
whole prefix defines it and as the other implementations with logits keep it
([llama-modchip](https://github.com/synchopate/llama-modchip), omlx). Reading the main coda's caches
instead would save memory but give a reference no model computes; it was not built. The own caches
cost 12.3% more KV: 1,140,621,312 bytes against 1,015,283,712 for two sequences of 4,096 tokens, and
543 MiB against 484 MiB in the startup's KV line at a 16,384-token context. A sequence's image holds
them, so the context cache's tiers, the prefix cache file and slot files keep the second coda too.
Each coda reads its weights in its own pass; one pass over both rows, which would save part of the
cost, is not built. Every route runs it: prompt chunks and spans, decode, the verification rows of
DSpark and DFlash2, branches, shared prompt passes, with and without CUDA Graphs, experts on the
GPU, in host memory or on disk, tensor parallelism and `ninfer-perplexity`.

| LoopCD | Prefill, tok/s | Decode, tok/s | DSpark, tok/s (tokens a round) | DFlash2, tok/s (tokens a round) | Mean NLL, 9,948 tokens |
|---|---:|---:|---:|---:|---:|
| off | 7.46k | 140.6 | 144.1 (2.50) | 147.8 (2.62) | 1.867165 |
| `hidden`, omega 0.3 | 7.44k | 140.6 | 147.2 (2.55) | | 1.878865 (+0.63%) |
| `logits`, omega 0.5 | 6.71k (-10.1%) | 120.9 (-14.0%) | 107.8 (2.11) | 134.9 (2.68) | 2.030503 (+8.75%) |
| `adaptive`, omega 1.0 | 6.69k (-10.3%) | 120.7 (-14.2%) | 101.6 (1.98) | 112.6 (2.24) | 2.238236 (+19.87%) |

UD-IQ4_XS on an RTX 4090 (450 W, PCIe 4.0 x16), MXFP8 KV, experts on the GPU, a CUDA 13.4.3 build
for `75;80;86;89;120a`, December 1, 2026: `ninfer`, greedy, thinking off, 256 tokens after an
instruction and the first 48,000 characters of WikiText `00.txt` (11,665 tokens), one run each; the
NLL column `ninfer-perplexity` over the first 40,960 bytes. Without LoopCD the build gives release
2026-12-01.4's text and NLL bit for bit. In each mode the text is the same with `--spec none`,
DSpark and DFlash2 and without CUDA Graphs (`logits` 109.5 tok/s, `adaptive` 109.6). With a drafter
the cost follows the drafts the guided model accepts: DSpark keeps 2.11 and 1.98 tokens a round
against 2.50 and loses 25.2% and 29.5%, DFlash2 keeps 2.68 and 2.24 against 2.62 and loses 8.7% and
23.8%. omlx reports 10% of the prefill and 13% of the decode for its adaptive mode on an M5 Max.
`ninfer-perplexity` scores 12.4% slower (1,906.5 against 2,176.5 tokens a second). LoopCD targets
reasoning, which this does not score; with llama-modchip, hksdpc255 measured 563 multiple-choice
questions at 68.21% without LoopCD, 69.27% with LoopCD-Hidden, 71.23% with `logits` at 0.5 and
71.58% with `adaptive` at 1.0 ([#580](https://github.com/iamwavecut/ninfer-all/issues/580)).

After a 558-token prompt (128 tokens), experts in pinned host memory give the device's text in
every mode, and `logits` costs them 11.1% of the prefill (5.51k to 4.90k tok/s) and 14.7% of the
decode (127.0 to 108.3), against 10.4% and 14.1% with the experts on the GPU (6.15k to 5.51k, 148.6
to 127.6). Divided over two RTX 4090s (`--tensor-parallel`) `logits` gives the same text with
DSpark and without, prefills at 4.38k against 4.63k (-5.4%) and decodes at 102.3 against 115.0
(-11.0%), 186.6 against 199.8 with DSpark. The split's text departs from one card's in every mode,
as without LoopCD ([expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#numerical-checks)); its mean NLL lies 0.05% below one
card's without LoopCD, 0.08% with `logits` and 0.11% with `adaptive`.

## Expert residency

`--expert-residency device` keeps the routed banks on the GPU. `host` keeps them in pinned host
memory and `disk` in the artifact's files, read through the OS page cache. Both run the experts
with the resident kernels on the GPU, except the share of decode and verification misses that CPU
threads compute, through the transport Gemma 4 and Flint use
([Gemma 4's expert residency](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) describes the layer banks, the cache, its
rounds and the growing KV): a whole-layer bank for a prompt chunk's missing experts, prompt spans
of up to eight chunks run visit by visit (each visit's missing experts cross the bus once a span,
and the outputs equal chunk-by-chunk; a span holds a whole chunk call's buffers for each of its
chunks, 1,800 MiB for 8,192 tokens), a cache of the experts decode routes most
(`--expert-cache-mib`), and a CPU share of a decode call's misses
(`--expert-dma-share`, `--expert-cpu-threads`; at 9 to 64 tokens when the call's experts take the
vector kernels, [GGUF products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)) computed from the stored blocks into the same
2^-32 fixed-point sums
as the GPU's, so outputs do not depend on the split. A model whose calls run on
BF16 rows (UD-Q8_K_XL, [above](#what-runs)) has no CPU share: the GPU copies every miss. At startup the cache takes
the most routed experts of the build's routing profile for this geometry, recorded over four chat
requests unlike the measured ones (`--expert-profile PATH` reads another); from then on it follows
the routes.

On the RTX 3090 above, the greedy essay, 384 tokens: with host experts the cache (13.1 GiB) holds
every expert the profile routes, and decode reaches 100.3 and 100.8 tok/s in two runs (100% hits)
and 117.8 with DSpark, against 109.7 and 125.3 on the device; disk experts, the artifact in a warm
page cache, 99.9 and 114.3 with DSpark. Without the profile the cache fills as the first requests
route: host 86.2 and 87.7 tok/s (95.1% hits), disk 45.6 (93.5%). The profile adds 0.6 to 0.9 s to
a host start and 1.6 s to a disk start. With a cache of part of the experts the profile also raises
the hits: with `--expert-cache-mib 8192` (1,879 slots) a build of November 21 decoded 1,536 tokens
1.05 times as fast (85.2 and 87.8 tok/s against 81.1 and 83.1, 98.2% hits against 97.3%), and its
first 384 tokens 0.89 to 0.99 times as fast in three pairs (73.6-77.9 against 79.0-83.0; with
4,096 MiB 0.98 times on the essay and 0.89 times on the Python task), each run's text equal to the
device's. The build of November 22 no longer decodes the first tokens slower: three essays after
a start decode at 87.1, 90.0 and 89.9 tok/s with the built-in profile and at 87.3, 90.1 and 90.0
with an all-zero one (8,192 MiB, the same text). With 4,096 MiB the CPU share, 18 pinned threads
by measured speeds, decodes the three essays at 61.6-61.9 tok/s against 58.8-59.5 with
`--expert-dma-share 1`, which copies every miss, with the same text.
