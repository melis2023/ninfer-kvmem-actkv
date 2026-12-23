# Flash-Next execution

Trace the model and its buffers through a forward pass.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## Execution

- The residual is a four-stream hyper-connection stack kept in FP32 between layers.
  A read of more than eight tokens runs from Ampere on in three launches that keep the normalized
  stack and the gate logits out of device memory
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-attention-on-tensor-cores)); older cards run cuBLAS
  products beside FP32 kernels.
- The 36 Gated DeltaNet layers run the Qwen3.5 GDN kernels with a sigmoid output gate; the 12 sparse
  attention layers run the block indexer and attend only to the blocks it selects (plain dense
  attention below 2,051 positions). A call of more than eight tokens attends on tensor cores where
  they measured faster than the SIMT kernel (1,024 queries over 2,051 positions): on Blackwell in
  every KV format, on Ampere and Ada in all but the 8-bit-key formats `rk8v4`, `fp8` and `k8v4`, on
  Turing in all but `bf16` and `bf16p`, whose BF16 tiles it emulates. Volta keeps the SIMT kernel.
  One CTA per token and KV head takes the head's twelve query heads as one 16-row tile against
  32-position tiles of the selected keys and values. A BF16 cache scores exact BF16 products in FP32
  and takes the probabilities in three BF16 parts, all 24 bits of each; FP16 tiles (an FP16 or a
  decoded cache) take the query and the probabilities in two FP16 parts, about 22 bits of each; the
  softmax and the sums stay FP32. From Ampere on an `int8` cache enters s8 products as it is stored,
  against three 8-bit digits of the query and of the probabilities
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#prompt-attention-on-tensor-cores)). The outputs are not the SIMT
  kernel's bits, so a later layer's indexer can select other blocks
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#prompt-attention-on-tensor-cores)).
- The PLE layer reads its 16 n-gram rows per token from the table's file (IQ4_NL rows decoded on
  the GPU).
- A layer's projections of one input run together: the GGUF ones quantize the input to q8_1 once,
  and the BF16 ones that a call of up to eight tokens runs as vector products (a Gated DeltaNet
  layer's `a` and `b`) share one launch, on a side stream beside the layer's q/k/v and z products.
  On an RTX 3090 (350 W, two passes each) that made the Coder IQ1_M release with host experts decode
  82.1-82.3 and 86.0-86.1 tok/s without drafts on code and prose instead of 81.4-81.6 and 85.2-85.4,
  and 112.3-113.2 and 99.8-100.3 with three MTP drafts instead of 111.5-111.8 and 99.1-99.4, with
  the same tokens. The router's top-10 selection for up to eight tokens runs in its logits launch,
  in the CTA that finishes last: each lane sorts its logits once (sixteen of 512 experts, eight of
  256) and the ten rounds take the lanes' sorted heads
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-3090)). Each product and selection keeps the bits
  of its own launch.
- The 512-expert MoE groups each layer's (token, expert) pairs by expert on the GPU and runs one
  pass over each selected expert's rows for all of its tokens, through device tables of expert base
  pointers: an expert is read wherever the table points, in device memory, a cache slot or the
  pinned host block. Up to eight tokens run vector products; wider calls run ggml's integer
  tensor-core matrix kernel (IQ1_M experts once a call routes more than 16 rows to each expert,
  unless `--iq1m-experts vector`) over the routed pairs from device memory; up to 64 tokens an
  expert with at most eight pairs keeps the vector products, in every placement, so that the CPU can
  compute it as the GPU does. The choice depends only on the call's width and the expert's pairs,
  and a prompt chunk of up to 64 tokens runs alone in every placement (without the lossy
  `--expert-tail-skip`), so a call's result does not depend on where its experts reside. The matrix
  kernel runs one CTA per row tile and per column tile that holds pairs (the sort that groups the
  pairs lists those tiles for each tile width), and its products stop at a tile's last column,
  rather than one per expert and possible column tile
  (on an RTX 3090 with IQ3_S host experts, a 31,865-token prompt prefilled at 1.71k instead of 1.61k
  tokens/s). That kernel reads a 640-value down row in 256-value steps, so it decodes the bytes
  after a down matrix as the down's blocks: in a bank they are the next expert's down or zeros after
  the last one, and every cache or stream slot keeps zeros after its down, which a smaller down from
  another layer does not uncover (another format's bytes there can hold a non-finite scale, and NaN
  follows). With host experts, a wider prompt call first copies the routed experts the cache does
  not hold into a device pool on each GPU (0.7 GB for Q2_0), a bank per projection laid out as the
  host's, so experts adjacent on the host cross the bus in one copy and each expert crosses it once
  per chunk; zeros follow each run of copied downs. While the cache has free slots, such an expert
  goes into one of them instead, and later calls find it cached. On one GPU a prompt longer than a
  chunk, or the steps of several prompts prefilling at once, run in spans of up to eight chunks
  layer by layer: each layer runs its attention over every chunk of the span, then its experts over
  every chunk, so the layer's uncached experts cross the bus once per span, during the attention
  phase that precedes them, and a span's short last chunk runs from the same pool (a 5,669-token
  prompt prefilled at 1,334 instead of 678 tokens/s on an RTX 3090 when spans came; the bank-shaped
  pool and the two phases then took a 9,297-token Q2_0 prompt from 1.12-1.18k to 1.35k tokens/s from
  a cold expert cache). Streamed [FP8 experts](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#fp8-experts) run in spans too, and
  so do the windows that [`ninfer-perplexity`](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html) scores. The expert phase runs a
  whole span's chunks in one call (16,384 tokens of sixteen 1,024-token chunks under
  `--max-concurrency 1`) while that call's workspace takes at most a quarter of the memory free
  when the engine starts, else eight chunks, else 6,144 tokens; each chunk is routed on its own,
  so the matrix kernel takes 128-column tiles rather than the 32 of a
  1,024-token chunk. A last chunk of up to 64 tokens (eight with `--expert-tail-skip`) runs alone,
  after the layer's wider calls, since it may copy experts into cache slots those calls read (with
  IQ3_S, a 31,860-token prompt's expert matrix products took 4.47 instead of 6.52 s on an RTX 3090 at
  4,096 tokens a call). Between prompts the workspace these calls take beyond the others' is cache
  slots ([the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)), and a group never takes more than the span's
  tokens (8,192 under `--max-context 8192`). With IQ3_S, a 31,865-token prompt in BF16 KV prefilled
  at 2.94-2.95k tokens/s with whole-span calls against 2.74-2.75k at 6,144 tokens a call on an RTX
  3090 (the expert cache 240 MiB larger, decode with the same tokens at 56.8-57.5 against 57.2-57.6
  tok/s) and at 7.48-7.60k against 6.99-7.14k on an RTX 5090 (decode 85.7-85.9 against 84.2-86.1
  tok/s); calls of 8,192 and 12,288 tokens took the RTX 3090 to 2.83k and 2.84k, and whole spans
  whose workspace stayed out of the cache to 2.93k with 1.5 GiB less expert cache. Latent experts
  ([Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html)) run a group's call in slices of 2,048 tokens and keep 6,144-token groups:
  whole spans prefilled Edge0-120B at 2.42-2.43k against 2.45k tokens/s.
  With two prefill buffers (the default with the automatic expert cache, `--expert-prefill-buffers`)
  the pool has two buffers that consecutive layers alternate between: each layer's copies start as
  soon as the layer two back is done with its buffer, while the layer before it runs. A thread of
  its own issues each layer's copies, hundreds of operations that would otherwise hold the launching
  thread while the copy queue is full, so the layers in between keep being launched. An engine of
  one sequence (`--max-concurrency 1`, the CLI) keeps no other prompt waiting behind a step, so its
  spans take sixteen chunks where the further eight chunks' planes (46 KiB a token) fit 1/24 of the
  memory the device has free at startup: in a prompt past eight chunks each layer's uncached experts
  then cross the bus half as often ([Expert placements](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#expert-placements)). Weighted expert
  outputs are summed in fixed point, so the result does not depend on the order experts finish in.
- With device experts on one GPU, prompts run in the same spans: each layer runs its attention over
  every chunk of the span, then one expert call over the device banks for each run of the span's
  chunks wider than 64 tokens. A chunk of up to 64 tokens runs alone: an expert call chooses its
  kernels by its width up to there (the decode form up to eight tokens, then the vector products
  for the experts with at most eight pairs), while the rows of a wider chunk take the matrix kernel
  in a call of any width. IQ1_M routed experts take the matrix kernel only in a call that routes
  more than 16 rows to each expert to their gate and up products and 6 or more to their down
  products, so with them a chunk runs alone up to that width: 819 tokens with 512 experts and ten a
  token (the IQ1_M Coder), 512 with 256 and eight. Every row's products and fixed-point sums are
  then those of its chunk alone, so a span computes the bits its chunks would one by one; several prompts' chunks read each
  routed expert's weights once. The span and its call's workspace take memory of their own (1.6 GiB
  for eight 1,024-token chunks on the IQ1_M Coder): at startup, once the caches and the drafter are
  in, the span is the widest of eight, four and two chunks whose planes and workspace fit the
  memory then free less 1 GiB or a quarter of it, and with none, every prompt step is one chunk.
  Streamed KV copies each layer's history to the device once per span
  ([streamed KV](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv)), so there the span with that workspace is eight
  chunks or none. With none, the rest of startup runs first. The executor then tries eight
  chunks, or more for a single sequence with small chunks, GGUF experts and no block drafter
  (up to 4,096 tokens for the longer span). It halves the number until the planes leave
  128 MiB free, down to two chunks. It groups as many tokens of the span as fit that margin,
  halving the group down to two chunks. A group can use the staging key plane for scratch
  after attention. A group's chunks run their experts in one call; without a
  group each chunk runs its own (at 1,048,576 positions on an RTX 3090, eight chunks in groups of
  four took 709 MiB).
- A prompt chunk whose rows produce no logits (each chunk before the prompt's last, and a scoring
  call's chunks before its first scored position) runs the last layer, a sparse attention layer,
  only up to its key/value and indexer-key appends. In a span, the last layer's expert calls run
  only where one of their chunks produces logits, so those experts cross the bus less often. With
  MTP every chunk runs whole, since the MTP block reads each position's final stack. The appended
  rows come from the same projections and kernels, so caches, states and logits keep their bits.
- Decode steps, verifications of up to 64 tokens and prompt chunks of up to 64 tokens (eight with
  `--expert-tail-skip`; every verification and prompt chunk where half the free memory cannot hold a
  slot pool) of GGUF host experts run in two stages. A kernel splits the call's routes into the
  cached experts, which run at once, and the missing ones. A call of up to eight tokens posts them
  to a host service through mapped memory, without a host synchronization; the service copies each
  missing expert into the slot of the layer's least recently used expert of the lowest frequency
  tier (or into staging, or the CPU computes its share), the layer waits for it (on the device in a
  replayed graph, on the host in an eager pass such as a prompt chunk's), and the second stage runs
  it. A wider call runs eagerly and as over device banks: the host waits for the split, copies the
  missing experts into cache slots or into half of the 128 MiB staging, a round at a time, and each
  round's products run while the next round's copies cross the bus; in a call of up to 64 tokens CPU
  threads meanwhile compute a share of the missing experts with at most eight pairs, the ones the
  GPU would run on the vector products. The service spins for half a second after each pass start,
  call and served request; asleep, it still looks for requests every 10 ms, since a replayed layer
  posts its request from the device and no host call wakes the service for it. The decode form of
  the expert kernels needs no sort or memset: one small kernel lists each slot's pairs, quantizes
  the tokens' inputs once and zeroes the sum; a block of the fused gate/up kernel takes 32 rows of
  one expert and quantizes its piece of the middle for the down kernel itself; the down kernel takes
  one block a multiprocessor, whose warps share the call's experts and rows evenly and decode an
  expert's rows once for all its tokens. The decoding of Q2_0, the routed
  experts' format, is integer-throughput bound, so its activations come transposed and its codes
  need two operations a word. The shared expert runs on a second stream meanwhile. All of it is the
  separate kernels' arithmetic bit for bit. Device and disk experts take the same decode form in one
  stage, the shared expert on the second stream as well: on an RTX PRO 6000 Blackwell Server (600
  W), the UD-IQ2_XS release with device experts and no n-gram table decoded a 300-token greedy
  answer at 131.2 instead of 118.9 tok/s, with MTP and 4 drafts at 171.3 instead of 153.0, and with
  disk experts at 70.6 instead of 67.5, the same bytes (November 10, 2026).
- The expert cache counts the routes each forward pass took (decayed per token) and, between
  passes, copies the experts it needed most into its slots and points the tables at them: for
  every layer with mapped misses, and after a prompt chunk with staged ones. With disk experts the
  cache works per layer instead: once a layer has routed its tokens, the experts it lacks are read
  into [slots](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#slots-of-the-expert-stream) the call does not need, and only then do the layer's
  experts run. A prompt longer than a chunk runs in spans. On one GPU the standard GGUF layers
  can run several chunks' experts in one call. Wide calls can read the next layer's experts
  while the current layer runs, keeping its slots until it finishes. Other layouts run each
  chunk's experts separately and reuse the slots across the span.
  The MTP block's experts
  (stored as Q8_0, wider than the text layers') have slots of their own, for the experts of one
  draft step of eight tokens (80 slots), when the rest of the budget still holds a text layer's
  widest call; the text layers' slots are then sized for their own experts (11,815 Q2_0 slots
  instead of 3,504 on an RTX 3090). Only drafts run the block's experts: with 80 slots instead of
  one for each of its 512 experts, three drafts every round gave 78.5 instead of 65.8 tokens/s at
  two requests and 103.6 instead of 79.4 at eight (aggregate, RTX 4090, Q2_0, the mean of two runs
  at eight), and one request's two runs 60.2 and 55.6 against 52.6 and 54.4.
- A decode step (one token) replays a CUDA graph per pipeline stage, captured at startup and
  shared by the sequences: a step of another sequence than the last captures it again and updates
  the graph in place; the token's position reaches the sparse-attention kernels in device memory.
  Disk experts replay them as well: the staged misses bring each layer's missing experts into the
  expert stream's slots while the step waits on the device. With `--expert-misses mapped` or
  row-scaled FP8 experts, whose native kernel reads the operands the stream writes into its tables,
  their steps stay eager. `--no-cuda-graph` decodes eagerly everywhere.
- With MTP, a verification of one request (at most eight tokens, so its experts take the vector
  products) replays graphs of its own the same way, and so does the draft chain of one request on
  one GPU, host and disk experts included; several requests' rounds and the MTP catch-up run
  eagerly. With staged host misses the MTP block serves its draft steps' missing experts (at most
  eight tokens a step) as a decode layer does, copied or computed by the CPU, so the drafts follow
  the block's own routing. On an RTX 4090 with the IQ3_S release's host experts (EPYC 7742, 64K
  context, three drafts with `--draft-min-p 0.5`, 256 greedy tokens after a code prompt, a prose
  prompt and a 31,865-token document, once per `--kv-dtype` format) serving those misses instead of
  dropping them committed 5-21% more tokens a round and decoded 1.025 times as fast (geomean of 27
  pairs, 0.959-1.092; slower in 4, the two largest losses after the document).
- A pass whose layers may wait on the device for their missing experts ends synchronized: CUDA
  loads a kernel lazily at its first launch, a load may wait for the device to go idle, and a
  launch during such a wait would deadlock with the service it waits for.
