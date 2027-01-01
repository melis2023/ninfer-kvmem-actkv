# Flint

NInfer runs Recursive's [Flint](https://huggingface.co/RecursiveSI/flint) (`FlintForCausalLM`), a
39.8B-parameter mixture-of-experts coding model with about 2.5B parameters active per token, from a
llama.cpp GGUF: Unsloth's [UD-Q4_K_XL](https://huggingface.co/unsloth/flint-GGUF) or any other
quantization of the release. It is its own model family next to Qwen3.5, Flash-Next and Gemma 4:
its own executor (`src/models/flint`) and Engine core (`src/runtime/engine/flint_core`), sharing
the Qwen3.5 frontend for tokenization, chat templates, output parsing and the serving protocols.

## What runs

- **The model.** 49 blocks of hidden width 2048 with grouped-query attention (32 query heads over 4
  key/value heads of width 128), per-head QK RMS norms and a learned sink logit per query head that
  joins each softmax denominator. 35 blocks attend over a sliding window of 513 positions (the
  query's own and the 512 before it) with NeoX RoPE (theta 10,000); 14 full-attention blocks carry
  no positional encoding at all. Blocks 0 and 1 run a dense SwiGLU MLP (6144); the other 47 route
  each token to 6 of 256 experts (SwiGLU, width 512) by sigmoid scores renormalized over the six,
  beside an always-active shared SwiGLU expert (1024). An untied 150,144-token head.
- **The weights stay the GGUF's blocks.** Every matrix keeps its ggml format (UD-Q4_K_XL mixes Q8_0,
  Q6_K, Q5_K, Q4_K, IQ4_XS and IQ3_S), imported row for row without requantization and multiplied by
  the GGUF kernels: vector kernels for up to eight tokens and, for host or disk experts the device
  cache does not hold entirely, for decode and verification calls and short prompts of 9 to 64 while the CPU computes
  a share of the misses (the default), otherwise where they are no slower ([GGUF
  products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)), integer matrix kernels for prompt chunks and other
  wider calls, the expert products over the routed experts only. The router, norms and sinks are
  FP32 vectors.
- **Attention.** Prompt chunks run llama.cpp's tensor-core flash attention with the sinks added to
  its softmax, each tile of query rows over only the key blocks its rows see (a sliding block's
  window in the staging ring, a full block's causal prefix); decode runs a kernel of its own: one block per sequence, KV head and key split, whose
  eight warps are the eight query heads of a KV head reading each key tile once, merged with the
  sinks in a second pass. The sliding blocks keep a ring of 768 positions per sequence in F16, the
  full-attention blocks every position, in F16 or in a quantized `--kv-dtype` format
  ([below](#kv-cache)). Full and sliding layers use the same fixed F16 prompt buffers in stream order.
  The larger of the two spans determines their size. A full buffer that grows with the
  context keeps separate storage because the window needs all its slots from the first chunk.
- **Requests.** One to 64 concurrent sequences (`--max-concurrency`), prompt chunks of 2048
  tokens (1024 or 512 on a card without room for them), prefix reuse across turns and requests
  with host-memory images ([below](#prefix-reuse)), branched reads for
  [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions)
  (wide choices use letter-digit codes when the tokenizer groups digits,
  [how the labels move](#rounding-with-the-pass)), structured output, streaming, causal scoring
  (`ninfer-perplexity`), and the model's GLM-4.7 tool calls
  (`<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>`) returned as
  OpenAI tool calls, each value read by its declared parameter type. A forced `tool_choice` ends
  the generation prompt with `<tool_call>NAME`, and `<arg_key>` where the function requires a
  parameter, so the model continues with the arguments; a reply that makes another function of the
  name returns as text.
- **Dependent launches.** On sm_90 and newer cards the decode graph launches each kernel as a
  programmatic dependent of the one before it
  ([programmatic dependent launch](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html#programmatic-dependent-launch)).
  Greedy decode on an RTX 5090 went from 334.9 to 358.0 tok/s with the same tokens.
- **Shared expert beside the routed experts.** A decode or verification call of up to 8 rows with
  device experts runs the shared expert on a second stream of its graph, beside the router and the
  routed experts, and joins it before the FFN combine. Greedy decode on an RTX 5090 went from
  363.3 to 407.7 tok/s with the same tokens. With host or disk experts the shared expert runs while
  the missing experts arrive ([expert residency](#expert-residency)).
- **Expert read-ahead.** With the experts on the GPU, a decode call of one row guesses each MoE
  block's experts from the block before: its FFN combine also writes its output normalized for the
  next block's router, which scores it on a side stream, and the next block reads its four likeliest
  experts' rows into L2 while its attention runs. A card reads at most as many experts as a quarter
  of its L2 holds, none below two. The reads change no value. Greedy decode on an RTX 5090 went from
  400.9-401.1 to 412.1-412.3 tok/s with the same tokens; reading 3, 5 or 6 experts ran 409.9, 411.6
  and 410.0 tok/s against 412.2 for four. Where the weight read-ahead of the next item runs, it
  takes this guess's place.
- **Weight read-ahead.** With the experts on one GPU, a narrow decode or verification call reads
  each block's weights into L2 ahead of the kernels that take them, on two lanes beside the call's
  stream ([weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): at a block's start its output
  projection, shared expert and router, then the next block's QKV rows, as far as the L2 cache
  holds them. A Blackwell card launches in calls of up to eight rows and an earlier card in calls
  of one or two; a card whose L2 cache is under 16 MiB launches none. The reads change no value.
  On an RTX 5090 (2026-12-07) the two turns of a chat went from 429.7 / 419.1 to 460.2 / 450.2
  tok/s without drafts and from 446.7 / 424.6 to 478.1 / 456.6 with lookup drafts, and 1, 2, 4 and
  8 requests without drafts from 427.8, 659.3, 993.4 and 1,337.4 to 457.4, 728.9, 1,044.6 and
  1,380.3, with the same tokens. One request gained 7.2-7.5% in each KV format (`fp16` 429.7 to
  460.6 tok/s, `int8` 425.2 to 456.4, `rk8v4` 424.9 to 455.9, `rk4v4` 420.1 to 451.5). With the
  expert guess beside the lanes one request ran 449.7 / 441.0. A 24 GB card keeps the experts in
  host memory and launches none: an RTX 4090 decoded at 216.5 / 212.4 tok/s before and 216.8 /
  211.8 now.
- **Grouped experts.** A call of two to eight tokens runs the [grouped expert
  products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products). On an RTX 5090 with INT8 KV and sixteen slots, 1, 4, 8 and 16
  simultaneous requests without drafts decoded at 457, 1,082, 1,423 and 1,587 tok/s before the
  change and at 457, 1,142, 1,493 and 1,568 with it. These are aggregate rates from one interval
  per width. In four alternating single-request runs the two builds gave 450.7–451.3 tok/s
  and identical reasoning and answer bytes on fourteen prompts (December 8, 2026).
- **Router clears the expert sums.** The decode call's router kernel, whose last block selects the
  routes, also zeroes the block's fixed-point expert sums, so the graph has no memset node per MoE
  block. Greedy decode on an RTX 5090 went from 411.7-411.9 to 421.9 tok/s with the same tokens.
- **Routes ranked among each warp's best.** The router's selection ranks each expert among the
  candidates of its block's warps, each warp's best eight by 31 shuffles, not against every
  expert: an expert below eight overall is below eight among the candidates, so the routes are the
  same, in the same order. Greedy decode on an RTX 5090 went from 419.2-419.4 to 420.5-421.2
  tok/s, both orders, with the same tokens. Inkling 2's and DeepSeek-V4.1's routers rank the same
  way; Gemma 4's ran 0.9-1.1% slower so on an RTX A5000 and keeps its vector reads.
- **Prompt chunks without logits.** A chunk before the prompt's last, or before a scoring call's
  first scored position, runs its last block only up to the key/value store: that block's attention
  output and experts feed only the head. The stored rows are those of the whole block, so caches and
  logits keep their bits.
- **Reasoning.** The release's chat template has no thinking switch: the model opens `<think>`
  itself when it decides to reason, and the reasoning arrives as `reasoning_content`.
  `enable_thinking: false` (or `reasoning_effort: "none"`) closes an empty reasoning block after
  the assistant marker, the switch GLM's templates use for the same role-marker format, and Flint
  then answers at once; [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#typed-decisions) read their labels there.
  Without it, a one-label question puts about 10^-11 of the first token's probability on the
  labels, the rest on `<think>`. A thinking budget (`--thinking-budget`,
  `--default-thinking-budget`, a request's) counts the tokens of the `<think>` block the model
  opens; once reached, the engine closes the block with Qwen's early-close guidance and `</think>`,
  masks `<think>` for the rest of the response, and the model answers. `--reasoning-loop conclude`
  closes it the same way ([Serving](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html#openai-chat-completions)).
- **Sampling defaults.** The release's: temperature 1.0, top-p 0.95, top-k 20.
- **Speculative decoding by context lookup.** Recursive publishes no draft model. `--lookup-ngram
  N` proposes what followed the last N tokens' earlier occurrence in the sequence (up to
  `--lookup-draft-tokens`, 7 by default and at most): the occurrence the sequence was already
  copying while it still matches, for 64 tokens past an edit the nearest occurrence of its last four
  tokens within 64 positions of that copy, else the newest, and the target verifies the proposal in
  one pass of decode rows; the output is the one plain decoding gives. Several requests share a pass of
  at most eight rows ([how the Engine divides them](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots)). Without `--spec`
  Flint drafts with `--lookup-ngram 8` on servers of up to eight slots
  ([speeds](#drafts-with-several-slots)); `--spec none` turns it off. A [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html)
  drafter trained for Flint drafts with `--spec dspine --draft-model PATH --draft-tokens N` (1 to
  7); none is published yet.
- **Expert residency.** The routed experts stay on the GPU, in pinned host memory or in the
  artifact's files, with a device cache and a CPU share of decode misses
  ([below](#expert-residency)).

Not built for this family: `--kv-dtype bf16p` (its packing keeps BF16 values, and the cache holds
F16 ones; [KV cache](#kv-cache)), MTP, DFlash and n-gram copy drafts, rotation scaling (`--rope-yarn`, `--rope-scaling-factor`: the
full-attention blocks have no rotation to scale), strict tool arguments and structured output beside
tools (Flint's tool markup has no grammar here), images and video (Flint reads text only), and pipeline
stages. Several
GPUs divide the routed experts instead (`--devices 0,1 --tensor-parallel`, experts on the devices;
[expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#expert-parallelism-of-the-other-moe-families)).

Prompt chunks stage the matrix kernel's tiles through `cp.async` (`gguf_matrix/<format>` and
`gguf_moe_matrix/<format>`, [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated)) at every
column tile, 16 to 128 columns, for UD-Q4_K_XL's IQ4_XS experts, its Q4_K and Q5_K matrices and
its Q8_0 attention, where the card's profile takes them, on the device or brought to it from host
memory or disk (16-byte aligned expert pointers, `MoeTable::aligned16`). Q6_K and IQ3_S keep the
synchronous loop. The values are those of the synchronous loop. On an RTX 3090 (350 W) with host
experts a 3,502-token prompt prefills at 6.07-6.08k instead of 5.02k tokens/s with the
synchronous loop, with the same perplexity.

## Converting

The converter reads the weights from the GGUF and the tokenizer, chat template and generation
config from the Hugging Face release:

```bash
mkdir -p models/flint/hf
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do
  curl -fsSL -o models/flint/hf/$f https://huggingface.co/RecursiveSI/flint/resolve/main/$f
done
hf download unsloth/flint-GGUF flint-UD-Q4_K_XL.gguf --local-dir models/flint

python -m tools.convert --model models/flint/hf --recipe flint_gguf \
  --source gguf=models/flint/flint-UD-Q4_K_XL.gguf --name Flint-UD-Q4_K_XL \
  --out models/flint-UD-Q4_K_XL-ninfer-v3.ninfer --device cpu
```

The conversion takes about 35 seconds on a 64-CPU container and writes one 25,109,604,096-byte
(23.4 GiB) `.ninfer` file. From UD-Q4_K_XL it holds attention in Q8_0 (Q5_K in 7 of the 49
blocks), the dense MLPs, token table and head in Q8_0, the shared experts in Q8_0, Q5_K or
IQ4_XS, the routed experts' [gate; up] banks in IQ4_XS, Q5_K, Q4_K or IQ3_S and their down banks
in Q5_K, IQ4_XS, Q6_K or Q8_0, block by block as the GGUF chose them.

Other GGUFs of the model convert the same way in any block type, BF16 included
([formats](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats)). bartowski's IQ2_XXS stores the gate and up rows of 11 blocks'
routed experts and of 23 blocks' shared ones in different types; the artifact then keeps them as
matrices of their own (12,034,598,656 bytes). Recursive's own NVFP4 GGUF stores beside each matrix,
and beside each expert's three, a factor that its products are multiplied by. The artifact
(22,917,917,440 bytes) keeps the matrices' factors in the text config (`matrix_multipliers`) and the
experts' as an FP32 `moe/expert_scales` row of gate, up and down factors, which the kernels, the CPU
share and expert parallelism apply. A GGUF with fewer experts per block than the release (a pruned
one, up to 256) converts with its own count.

## Running

To change the number of routed experts per token, see
[experimental MoE routing](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing).

```bash
# A chat server for four concurrent requests over 64K-token contexts.
ninfer-serve models/flint-UD-Q4_K_XL-ninfer-v3.ninfer --model-id flint \
  --max-context 65536 --max-concurrency 4

# One prompt from the CLI.
ninfer models/flint-UD-Q4_K_XL-ninfer-v3.ninfer --prompt "Write a binary search in Rust."

# Experts in pinned host memory, for a 16 or 24 GB card.
ninfer-serve models/flint-UD-Q4_K_XL-ninfer-v3.ninfer --model-id flint \
  --max-context 65536 --expert-residency host
```

With its experts on the GPU the model needs 23.4 GiB of weights, 0.7 GiB of workspace and, per
sequence, 28 KiB of F16 keys and values per token of context (its 14 full-attention blocks) beside
53 MiB of sliding-window rings: about 25.5 GiB for one 32K-token sequence, more than a 24 GB card
holds. With `--expert-residency host` the GPU keeps 1.9 GiB of weights, two layer banks of 624 MiB and a
cache of as many experts as fit, and the host pins 21.5 GiB for the routed experts; `disk` reads
them from the artifact through the OS page cache and pins 137 MiB of transfer buffers.

### Expert workspace

Gate/up and down use the same storage for their quantized inputs. Down also
reuses the FP32 product buffer once the middle operation has consumed gate/up.
The output head can use the expert workspace after the last block.

On a 575 W RTX 5090 (Linux, CUDA 13.4.92, PCIe 5 ×16), the UD-Q4_K_XL
executor workspace fell from 609 to 517 MiB with device experts and from
705 to 613 MiB with host or disk experts. The latter figures exclude the
layer banks and 8,192 MiB expert cache. One slot used 8,192 context tokens,
2,048-token prompt chunks and 2,282 input tokens. With greedy sampling and
no drafts, all three placements gave the same 64 output IDs. At
`--expert-dma-share 1` the host runs took 297–298 ms for the prompt with
either layout. Disk prompt time ranged from 690 ms to 6.4 s, including the
first read. The change saves workspace. Disk latency depends on the state
of the OS page cache.

## KV cache

Flint keeps its KV cache in F16 unless `--kv-dtype` names a quantized format; `bf16`, the default,
and `fp16` both select F16. `int8` (int8 codes over one FP16 scale per 64 values), `rk8v4` (the
same keys, and values as packed int4 over one scale per 32) and `rk4v4` (4-bit Lloyd-Max keys over
the same values) store the 14 full-attention blocks, the part of the cache that grows with the
context, in planes of codes and scales: a token's K and V there take 14.4, 11.2 and 7.7 KiB instead
of F16's 28 KiB. So do `fp8` (E4M3 keys and values over one FP16 scale a row, 14.2 KiB), `mxfp8`
(E4M3 over a power-of-two scale per 32 values, 14.4 KiB), `k8v4` (those E4M3 keys over NVFP4
values: E2M1 codes over an E4M3 scale per 16, 11.0 KiB), `nvfp4` (NVFP4 keys and values, 7.9 KiB),
`rk4v4-e8` (E8-lattice INT4 keys over the int4 values, 7.7 KiB) and `rk2v4-e8` (E8 root-code keys,
2 bits a value, over the same values, 5.9 KiB). The full blocks carry no rotary positions, so
`rk4v4` and the E8 keys rotate: a key row is stored as H k / 8, H the 128-point Sylvester-Hadamard
matrix, and the attention turns its queries by H / 16, which leaves every score as it was. Rotation lowered `rk4v4`'s mean NLL from 2.976107 to
2.954204 over 61,623 tokens (from 2.990424 to 2.965850 over 8,798) and raised `rk8v4`'s from
2.959716 to 2.962335 over 61,623 tokens (it lowered it from 2.967644 to 2.964361 over 8,798), so
`rk8v4` stores its int8 keys as they are. Values are never rotated. The sliding blocks' rings of 768
positions and a DSpine drafter's caches stay F16: a ring does not grow with the context. With
`ninfer-serve --kv-page-budget N` the full blocks' caches of every sequence share one pool of N MiB
instead of one `--max-context` cache each ([Shared KV page pool](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-kv-page-pool)).
Without a budget and with host or disk experts, sequences whose whole contexts do not all fit share
the room there is ([Shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches)): eight of 131,072 positions start on an RTX 4090.

Decode reads the planes in its key-tile loader, which holds the next tile in registers as its stored
codes and scales and decodes it as it enters shared memory, so the loads overlap the current tile's
work. On an RTX PRO 4500 Blackwell (200 W, CUDA 13.4) after a 29,108-token prompt, 256 greedy
tokens decoded at 188.5 and 188.1 tok/s with `int8` against 182.5 and 182.3 when each tile waited
for its decoded words, and at 188.0 and 187.7 with `rk4v4` against 183.2 and 182.8, with the same
text (November 23, 2026). A prompt chunk stores its rows into the planes and
attends over the sequence's rows decoded back to F16 up to the chunk's end, in one staging buffer
that every full block reuses: 2 KiB per context position (256 MiB at 131,072 tokens), growing with
the prompts beside an elastic expert cache and counted in the startup line's workspace. The codes
that `kv_store` writes, decoded on the host with their stored scales, stay within each coding's
error of the rows (or of H k / 8); `kv_load` returns that decode rounded to FP16 bit for bit; the
query rotation matches H q / 16 in FP64; and decode attention over the planes matches an FP64
attention over those rows (`ninfer_flint_kv_planes_test`).

| `--kv-dtype` | A token's full-block K and V | KV at `--max-context 40960` | Mean NLL, 8,798 tokens | Mean NLL, 61,623 tokens | 5K prompt: prefill, then decode | 30K prompt: prefill, then decode |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` or `fp16` (F16) | 28 KiB | 1,238 MiB | 2.971122 | 2.959979 | 1.86k, 67.7-71.2 tok/s | 2.36k, 60.6-63.0 tok/s |
| `int8` | 14.4 KiB | 692 MiB | 2.962291 (-0.30%) | 2.959655 (-0.011%) | 1.86k, 66.6 tok/s | 2.36k, 58.6 tok/s |
| `rk8v4` | 11.2 KiB | 560 MiB | 2.967644 (-0.12%) | 2.959716 (-0.009%) | 1.85k, 66.8 tok/s | 2.36k, 59.0 tok/s |
| `rk4v4` | 7.7 KiB | 419 MiB | 2.965850 (-0.18%) | 2.954204 (-0.20%) | 1.86k, 67.7 tok/s | 2.36k, 58.5 tok/s |

UD-Q4_K_XL on an RTX 3090 (350 W, PCIe 4.0 x16) with host experts and a 1,024 MiB expert cache, a
CUDA 13.4.3 build for `75;80;86;89;120a`, November 22, 2026. The NLL columns score the first 40,000
bytes and all 277,332 bytes of the WikiText file `00.txt` in 4,096-token windows at a 2,048-token
stride. That the quantized formats score below F16 is this text's spread, not a gain: `int8`'s
-0.30% over 8,798 tokens shrinks to -0.011% over 61,623. Speed: one server per format at
`--max-context 40960`, one run each (F16 twice), each prompt decoding up to 128 tokens. At 30K
tokens the planes decode 3-7% slower than F16, and the staging buffer adds 80 MiB of workspace at
40,960 tokens (805 against 725 MiB).

On an RTX 5090 with device experts, the plane formats decode 8-13% faster than F16 and prefill at
its rate. `rk2v4-e8` raises the mean NLL by 1.7-2.8%, `nvfp4` by up to 0.88% over 8,798 tokens and
0.20% over 61,623, the others by at most 0.19%:

| `--kv-dtype` | KV at 65,536 | Mean NLL, 8,798 tokens | Mean NLL, 61,623 tokens | 3,891-token prompt: prefill, decode | 63,198-token prompt: first token, prefill, decode |
|---|---:|---:|---:|---:|---:|
| `bf16` (F16) | 1,857 MiB | 2.958411 | 2.961401 | 21.1k, 431.4 tok/s | 4.5 s, 14.0k, 300.9 tok/s |
| `fp8` | 972 MiB | 2.956339 (−0.07%) | 2.962073 (+0.02%) | 21.1k, 485.5 tok/s | 4.5 s, 14.0k, 336.9 tok/s |
| `mxfp8` | 986 MiB | 2.964042 (+0.19%) | 2.962281 (+0.03%) | 21.1k, 484.6 tok/s | 4.4 s, 14.5k, 332.4 tok/s |
| `k8v4` | 768 MiB | 2.962083 (+0.12%) | 2.962673 (+0.04%) | 21.1k, 486.5 tok/s | 4.4 s, 14.2k, 340.1 tok/s |
| `nvfp4` | 564 MiB | 2.984373 (+0.88%) | 2.967412 (+0.20%) | 21.1k, 486.2 tok/s | 4.4 s, 14.5k, 340.4 tok/s |
| `rk4v4-e8` | 550 MiB | 2.948856 (−0.32%) | 2.960919 (−0.02%) | 21.1k, 481.9 tok/s | 4.5 s, 14.1k, 337.5 tok/s |
| `rk2v4-e8` | 437 MiB | 3.040046 (+2.76%) | 3.012957 (+1.74%) | 21.0k, 476.0 tok/s | 4.5 s, 14.1k, 325.9 tok/s |

UD-Q4_K_XL on an RTX 5090 (575 W), a CUDA 13.4.3 build for `75;80;86;89;120a`, December 19, 2026:
one greedy `ninfer` request per format with `--max-context 65536 --spec none` and 128 new tokens, and
the same WikiText scoring as above. This build's F16 NLL differs from the RTX 3090's above, so each
format is compared with the F16 run of the same build.

`sk4v4`, `sk4v2` and `sk2v2` store the full blocks in trellis-coded pages of 64 tokens
([Sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv)): 7.8, 6.0 and 4.3 KiB a
token. Prompts and decode steps read the pages as they are, without the F16 staging buffer.

`bf16p` is refused: it packs BF16 values, and Flint's cache holds F16 values, which the packing
would not keep.

## Prefix reuse

With the context cache on (the default), a prompt resumes from a state a sequence or the host store
keeps instead of prefilling those tokens again:

- **On its sequence.** A sequence keeps its state when its request ends, and a checkpoint of its
  sliding blocks' rings where the prompt's last user turn closes; the next turn of a conversation
  resumes from either.
- **From host memory.** Before another request takes a sequence, what it held goes to an image in
  pinned host memory: the rings (53 MiB) and the full-attention keys and values up to its length
  (28 KiB per token in F16, less in a [quantized format](#kv-cache)). A prompt on any sequence resumes from the longest image it starts with.
  `--host-kv-mib` (or `--host-cache-mib`) sets the store, 8 GiB by default, in 8 MiB pages that
  are pinned ahead of the images that need them, the first images' before the first request;
  the least recently used images go first, and a conversation's prefixes shorter than 1,024 tokens
  are not kept.
- **Shared prefixes.** A prompt chunk also ends where the frontend marks a prefix other requests
  share (the end of the leading system messages, of the tool declarations, a declared cache
  boundary), and the state there goes to an image too when saving it and copying it back take less
  time than computing its tokens again (about 50 tokens on). A waiting prompt can pick up a
  longer shared prefix before its first chunk. A disposable request (a decision read) leaves
  no image of its end.
- **Documents, files and slots.** A long last message also keeps a state inside it, where a later
  prompt with the same document and another question resumes; images go to a disk tier, a prefix
  cache file and session slot files ([Serving](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families)).

A sliding-window state cannot be cut back at will: the rings at a position hold the window before
it, and each block's window reaches further back through the blocks below. A prompt therefore
resumes only where a state was kept, not at an arbitrary common prefix. A sequence's own state can
go back a little: a next prompt that departs from what the sequence read after its last prompt (a
reply the template renders otherwise) resumes where it departs, the sequence taken back there,
while its rings still hold that position's window.

A turn that a stop string ends is the exception. Its state has read the tokens the cut removed, so
the sequence goes back to where the stop string's match began, the state its visible text
continues. The rings hold 768 positions for a window of 513, so that position's window is still in
them while the sequence has written at most 255 positions past it, less a round's drafts; the
full-attention rows are kept by position, and no state is copied. The next prompt resumes there
when it repeats the reply's tokens, as a client that sends token ids does: on an RTX 4090 with host
experts, after a reply of 184 tokens that a stop string cut at its 179th, the next request reused
199 of its 207 tokens, as after a reply that its output limit ended there, with and without
`--lookup-ngram`. A chat request renders the reply anew: with thinking off the generation prompt
ends in an empty reasoning block that the history does not carry, so the next prompt resumes from
the checkpoint at the last user turn whatever ended the reply.

## Measurements

For the current release in its default settings, see [Flint on each GPU](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#flint).

`ninfer_bench` against llama.cpp b11804's `llama-bench` on the same UD-Q4_K_XL GGUF (flash
attention on, F16 KV), one sequence, three repetitions each. NInfer's prompts are Flint-tokenized
source code, llama-bench's its own tokens; the experts a prompt reaches depend on its tokens. Decode
after 10,000 tokens follows a 10,000-token prompt (`-pg 10000,128` and `tg128 @ d10000`). The
23.4 GiB of weights fit only the RTX 5090, where both engines keep every expert on the GPU. On the
24 GB cards NInfer keeps the experts in pinned host memory (`--expert-residency host`) with the
cache it sizes itself, 19.3 GiB, and llama.cpp keeps the experts of its first four blocks on the
CPU (`-ncmoe 4`; with fewer, the 10,000-token prompt ran out of memory).

| Card | Engine | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---|---:|---:|---:|---:|
| RTX 5090 | NInfer | 15,670 | 14,656 | 347.7 | 314.6 |
| RTX 5090 | llama.cpp | 8,702 | 8,679 | 222.7 | 209.2 |
| RTX 4090 | NInfer, host experts | 12,423 | 11,466 | 210.2 | 188.0 |
| RTX 4090 | llama.cpp, `-ncmoe 4` | 4,868 | 4,725 | 165.7 | 149.4 |
| RTX 3090 | NInfer, host experts | 6,225 | 5,755 | 161.4 | 140.2 |
| RTX 3090 | llama.cpp, `-ncmoe 4` | 2,633 | 2,553 | 79.9 | 77.1 |

NInfer against llama.cpp: 1.80, 1.69, 1.56 and 1.50 times on the RTX 5090; 2.55, 2.43, 1.27 and
1.26 on the RTX 4090; 2.36, 2.25, 2.02 and 1.82 on the RTX 3090. NInfer's spreads stay under 1.1%.
llama.cpp's stay under 2.7% except its 5090 prefill of 2,048 tokens (±4.4%) and its 3090 decode
after 10,000 tokens (±7.4%); its 5090 decode after 10,000 tokens comes from a second run of five
repetitions, the first having spread ±22%.

| Card | Board power | Host CPU | CUDA | Build |
|---|---:|---|---:|---|
| RTX 5090 | 575 W | 2 × EPYC 9654 | 13.4 | `120a` |
| RTX 4090 | 500 W | Ryzen 9 7950X | 13.4 | `89` |
| RTX 3090 | 370 W | Threadripper PRO 3955WX | 12.8 | `86` |

Recursive's NVFP4 build beside UD-Q4_K_XL on an RTX 4090 (450 W, driver 620.73, CUDA 13.4),
December 23, 2026: one greedy request through `ninfer`, F16 KV but for the row marked INT8, 256
tokens after a prompt of Wikipedia text, one run a cell; the first token is the prompt over its
rate. The builds write different texts. NVFP4 is 22.9 GB, so its experts fit a 24 GB card beside a
short context, or beside 65,536 tokens with `--kv-dtype int8 --prefill-chunk 1024`; UD-Q4_K_XL's do
not.

| Build | Experts | Prompt | First token | Prefill | Decode |
|---|---|---:|---:|---:|---:|
| UD-Q4_K_XL | host | 4,064 | 0.23 s | 17,300 tok/s | 202.1 tok/s |
| NVFP4 | host | 4,064 | 0.23 s | 17,400 tok/s | 262.4 tok/s |
| NVFP4 | device, `--max-context 8192` | 4,064 | 0.25 s | 16,300 tok/s | 367.2 tok/s |
| UD-Q4_K_XL | host | 63,974 | 6.1 s | 10,500 tok/s | 143.0 tok/s |
| NVFP4 | host | 63,974 | 6.2 s | 10,400 tok/s | 171.6 tok/s |
| NVFP4 | device, INT8 KV | 63,974 | 8.6 s | 7,450 tok/s | 210.1 tok/s |

- **Context lookup.** `--lookup-ngram 4` at three drafts a round through `ninfer-serve` on the RTX
  5090, a greedy rewrite of a six-function Python module with type hints and docstrings (1,024 tokens, reasoning first):
  335.0 → 377.7 tok/s (1.13x), 164 of 255 proposed tokens accepted. The output equals plain
  decoding's.
- **A lookup keeps its copy.** RTX PRO 6000 Blackwell Server, ninfer-serve, `--lookup-ngram 4` at
  three drafts a round, greedy, 400 tokens, two server starts each, November 10, 2026: six prompts that show a source
  file as two versions (three identifiers renamed, small numbers changed) and ask for the first
  again decoded at 573.5-657.4 tok/s when the newest occurrence was always proposed and at
  648.5-701.2 tok/s keeping the occurrence being copied (1.055-1.156x); a code and a prose request
  decoded within 0.1%. The answers were the same bytes.
- **Lookup width.** RTX 3090 (350 W), ninfer-serve, host experts, greedy, thinking off, two server
  starts each, December 5, 2026: `--lookup-ngram 8` at seven drafts a round decoded a request to
  repeat a 2,000-token text word for word at 432.0-432.7 tok/s against 155.1 plain (2.79x); a story,
  a Python function and a summary of a 2,000-token text decoded within 1% of plain (151.9-156.1).
  `--lookup-ngram 4` copied at 443.9 and decoded the story at 150.9; three drafts a round copied at
  351.4. The answers were the same bytes as plain decoding's.
- **Typed decisions.** On an NVIDIA A40 (48 GB, `sm_86`, 300 W), `scripts/pods/decision_bench.py`
  (four sequences): about a 340-token state, 1, 4 and 16 questions answer in 118, 135 and 236 ms
  cold and 59, 95 and 203 ms once the state is kept; about an 11,660-token state in 2.20, 2.22 and
  2.39 s cold and 68, 118 and 274 ms warm. A cold read runs the state's last chunk and the first
  questions in one pass; reading them after it took 162, 195 and 299 ms (short state) and 2.24,
  2.27 and 2.44 s (long one).

### Drafts with several slots

Requests that decode together share a verification of at most eight rows: before every round the
Engine gives each request the copied tokens that commit the most tokens a second
([how it weighs them](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafts-with-several-slots)),
and a request whose lookup found nothing reads its next token beside them.

A server of eight slots, `--spec none` / default, decode tok/s of all clients. Each client sends
prompt after prompt and takes up to 300 greedy tokens an answer; the edits ask for a file of 45 lines
back with one change. UD-Q4_K_XL, a context of 4,096 tokens, December 25, 2026. Two RTX 3090 (400 W)
with `--tensor-parallel` and the experts on the GPUs, the mean of two runs:

| Text | 1 client | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Chat | 150 / 149 | 271 / 271 | 369 / 370 | 459 / 459 | 700 / 702 |
| Code | 150 / 151 | 270 / 272 | 369 / 371 | 460 / 461 | 705 / 708 |
| Edits | 147 / 531 | 268 / 596 | 370 / 633 | 465 / 652 | 704 / 707 |

One RTX PRO 4000 Blackwell with the experts in pinned host memory (`--expert-residency host`), the
mean of two runs:

| Text | 1 client | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Chat | 165 / 165 | 263 / 262 | 338 / 337 | 404 / 402 | 558 / 559 |
| Code | 165 / 166 | 266 / 266 | 343 / 342 | 410 / 408 | 573 / 568 |
| Edits | 165 / 470 | 272 / 514 | 371 / 529 | 439 / 542 | 607 / 615 |

The same card with the experts in the artifact's file (`--expert-residency disk`, a cache of 17.4 GiB
on the GPU), one run:

| Text | 1 client | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Chat | 145 / 146 | 217 / 215 | 265 / 278 | 327 / 334 | 467 / 493 |
| Edits | 157 / 444 | 252 / 481 | 334 / 465 | 385 / 506 | 592 / 593 |

## Numerical checks

- **Kernels.** `ninfer_flint_kernels_test` qualifies the executor's own kernels against FP64
  oracles at Flint's shapes: decode attention with the sinks, the QK norms with RoPE and their
  cache slots, routing, the norms and expert combination, the prompt and branch masks, and the
  F16-sum guard below.
- **Against an FP64 forward.** `tools/reference/flint.py` runs the model in FP64 over the GGUF's
  exactly decoded blocks. On the first 640 tokens of WikiText (past the 513-position window) NInfer
  scores a total NLL of 1,938.86 against its 1,931.84 (+0.36%), the same to the last digit with
  device, host and disk experts.
- **Against llama.cpp.** Perplexity on 120 KB of WikiText over the five 4,096-token windows both
  score alike: 15.270 against llama.cpp's 15.195 (+0.49%); per window the mean NLL differs by
  -0.012 to +0.022 nats. On 40 KB, device, host and disk experts give the same perplexity,
  19.560887.
- **Recursive's NVFP4 GGUF.** On 100 KB of WikiText over ten 2,048-token windows (RTX 4090, 1,024
  tokens scored in each) the mean NLL is 2.8409 against llama.cpp's 2.8358 on the same file. Device,
  host and disk experts give the same perplexity to the last digit, and the same greedy answer comes
  from device experts, host experts with the GPU alone or with a 0.3 CPU share, disk experts and two
  tensor-parallel ranks. `ninfer_linear_gguf_multiplier_test` checks the factors on the vector,
  matrix, SwiGLU and grouped expert kernels.
- **Branched reads and sequences.** `ninfer_flint_branches_real_test` (with
  `NINFER_FLINT_ARTIFACT`; `NINFER_FLINT_EXPERTS=host` or `disk` on a 24 GB card) checks that a
  branch alone reads bit for bit as a plain chunk of its tokens; that beside another branch, first
  or second, it reads the same whatever that branch holds; that a read joining the prompt's last
  chunk leaves nothing of its branches in the sequence; and that a prompt on the second sequence
  reads bit for bit as on the first, one decode step of both giving both the same row.
- **Shared prompt passes.** `ninfer_flint_shared_prompt_real_test` (with `NINFER_FLINT_ARTIFACT`)
  runs the prompts of four sequences in one pass, one past the 513-position window, and again with
  one cut over two passes. A pass repeats bit for bit, and each prompt reads the same bits beside
  other prompts of the same lengths. The next decode step lies nearer each prompt run alone than any
  other prompt run alone, and so do the passes' last logits, all but one in each check. A row of
  random tokens can sit where any rounding moves it far: of 24 random prompts of 130 to 193 tokens
  run alone, four moved 6 to 17 logits between one chunk and chunks of 64, and the cut pass's last
  row moved 19; the other rows lie up to 4.5 logits from alone (one chunk against two of the same
  prompt: up to 0.75).

### Rounding with the pass

The prompt route's rounding depends on the pass a row runs in: how many rows it has and how its
tokens spread over the experts. The same 51 tokens' last logits move by up to 1.5 (the largest
change over the vocabulary) when other rows share their pass, and by about 1 when their last three
run as vector rows, as a chat's last step does after its user turn closes. A typed decision's
labels move with it. For one choice about a 200-token state (billing, shipping, technical):

| Path | billing | shipping | technical |
|---|---:|---:|---:|
| FP64 forward | 0.819 | 0.017 | 0.164 |
| Chat, last three tokens as vector rows | 0.841 | 0.021 | 0.138 |
| Read alone | 0.787 | 0.025 | 0.188 |
| Read beside another question, first or second | 0.910, 0.901 | 0.011, 0.018 | 0.079, 0.081 |

`decision_bench.py` therefore fails two of its checks on Flint: a label's log probability against
a chat's moved by 0.60 (it allows 0.4), and against the same question read alone, a sure answer
(margin 0.5 or more) moved by 0.082 among 16 questions (it allows 0.03). No answer with a margin
of 0.1 or more changed its choice.

### F16 activation sums

The integer matrix kernels quantize a prompt chunk's activation to q8_1 rows. For Q4_K, Q5_K and
the other types whose blocks carry a minimum, each 32 values' sum is stored in F16 beside the
scale, and a sum past 65,504 becomes infinite. Flint reaches that range: on WikiText a routed
expert's SwiGLU product reaches 81,621 (FP64 oracle) and a 32-value sum 89,234 in block 46, whose
down banks are Q5_K, so the unguarded product turns the whole chunk to NaN. The executor therefore
scales such rows by a power of two before quantizing them:

- **Routed experts.** A SwiGLU row whose largest 32-value sum passes 16,384 is written times
  2^-k (the least k that brings it under) and its route weight is multiplied by 2^k. Both factors
  are exact in BF16 and FP32, so the weighted product equals the unscaled one wherever the
  unscaled one is finite; other rows are unchanged bit for bit.
- **Products added to the residual.** Where such a weight adds to the residual (in UD-Q4_K_XL the
  shared expert's Q5_K down rows of 12 blocks and the Q5_K attention output of 7), the
  activation's columns are scaled the same way together with the residual's columns, and the
  residual's columns are multiplied back after the product: the residual receives the same sum.
- **Decode and verification rows.** The vector kernels' q8_1 rows keep each 32 values' sum in F16
  too, and their Q4_K, Q5_K and IQ1_S products read it (`gguf::vector_activation_f16_sums`). A
  call of at most eight tokens therefore quantizes its routed SwiGLU rows with the same guard
  (`quantize_pairs`), scales the columns of the Q5_K products into the residual as above, and the
  CPU share of host and disk experts applies the same factors, so its products stay the GPU's bit
  for bit. Unguarded, such a sum turned a decode step's logits to NaN and its text to garbage.
- **Not needed elsewhere.** The other activations are RMS-normed rows; their 32-value sums are at
  most sqrt(2048) times the norm weights' largest 32-value L2 norm, which is 1,744 for the
  attention inputs, 7,603 for the FFN inputs and 209 for the head in UD-Q4_K_XL.

## Expert residency

`--expert-residency device` keeps the routed GGUF banks on the GPU. `host` keeps them in pinned host
memory and `disk` in the artifact's files, read through the OS page cache. Both run the experts
with the resident kernels on the GPU, except the share of decode and verification misses that CPU
threads compute, through the transport Gemma 4 uses
([Gemma 4's expert residency](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency) describes the layer banks, the cache, its
rounds and the growing KV):

- **Layer banks.** A prompt chunk's experts missing from the cache land in a whole-layer bank laid
  out like the resident bank; two banks let the next layer arrive while the current one computes.
- **Prompt spans.** A longer prompt runs up to eight chunks block by block, as on
  [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency), so each block's missing experts cross the bus once a span;
  the outputs equal chunk-by-chunk. A span of 16,384 tokens keeps 192 MiB of rows between blocks.
- **Short prompts.** With the experts in RAM a prompt step of up to 64 tokens shares its misses with
  the CPU as a decode call does, as on [Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#expert-residency). On an RTX 3090 (370 W, PCIe 4.0
  x16) a prompt of 16 tokens answered after 30 ms instead of 43 and one of 64
  after 55 instead of 117; with `--expert-cache-mib 3072` after 93 and 211 instead of 238 and 486
  (medians of four texts, one request, December 27, 2026; "instead" is release 2026-12-26.21).
- **Cache.** `--expert-cache-mib` (default: what is free after startup) holds the experts decode
  routes most, filled at startup from a routing profile (`--expert-profile`, else the built-in
  Flint profile recorded on coding, chat and reasoning requests). `0` keeps the banks only. A
  slot takes the room of its layer's largest expert, from 1.6 to 2.5 MiB with the layer's formats,
  and each layer gets about as many slots: on a 24 GB card the 19.3 GiB cache holds 10,564 of the
  12,032 routed experts.
- **CPU share.** Of the misses of a decode or verification call or a short prompt, CPU threads
  compute a share from the stored blocks while the GPU copies and runs the rest (`--expert-dma-share`, `auto` by default;
  `--expert-cpu-threads`). The CPU computes SwiGLU over the [gate; up] rows, the BF16 middle
  quantized as q8_1 and the down rows as the GPU's vector kernels do, into the same 2^-32
  fixed-point sums, so outputs do not depend on the split. A call of 9 to 64 tokens (decode,
  verification or a short prompt) has a CPU share when its experts take the vector kernels ([GGUF
  products](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products)); a call on the matrix kernel and every wider prompt chunk use the GPU.
- **Disk reads.** `--expert-mirror` spreads disk experts' reads over a second drive and
  `--expert-direct` lets the drive write them into device memory
  ([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).

On the RTX 3090 of the measurements above, with the cache NInfer sizes itself (`ninfer_bench`, one
sequence, three repetitions; three CPU threads take a share of the decode misses). Disk experts read
through the page cache of a host with 503 GB of RAM, in whatever state the earlier runs left it,
which shows in their spread.

| Experts | Cache | Prefill 2,048 | Prefill 10,000 | Decode 128 | Decode after 10,000 |
|---|---:|---:|---:|---:|---:|
| host | 19.3 GiB | 6,225 | 5,755 | 161.4 | 140.2 |
| disk | 19.4 GiB | 4,495 | 3,879 | 130.0 ± 7.1 | 108.8 |
