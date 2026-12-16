# Qwen4 execution

Trace weight transfers, attention kernels and streamed KV across GPUs.

[Return to Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html)

## Weight read-ahead

A decode step streams most of a layer's weights once, and between two kernels that stream them the
memory's bandwidth stays unused. A decode call of up to eight tokens therefore reads each layer's
weights into the card's L2 cache ahead of the kernels that take them. At a layer's start a kernel
on a lane beside the step's stream reads the mixer's output projection, the MoE's hyper-connection
matrices, the router and the shared expert, then the next layer's hyper-connection and input
projections, in the order their kernels come to them and as far as the L2 cache holds them. Two
lanes alternate, and a launch that runs late stops when the next one starts. The reads are
discarded, so no value changes. A card whose L2 cache is under 16 MiB launches none (an RTX 3090 has
6 MiB, an RTX 4090 72 MiB, an RTX 5090 96 MiB); a dense model launches none either, because its MLP
streams rows the whole layer long ([dense Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html)). Each device of a pipeline reads
ahead for its own layers. A device creates its lanes only where some call reads ahead, because idle
lanes are not free: tensor parallelism reads nothing ahead, and with two idle lanes a rank every
graph of a step replayed 7% slower on two RTX 5090s (307.6 tok/s against 326.8).

The same build also changes the decode step in these ways:

- **Q8 projections read as stored.** A Q8 projection of up to eight columns reads its codes
  straight into registers, four warps of four rows a block, instead of staging them in shared
  memory, and one launch reads the weights once whatever its width. The sums' order differs from
  the staged kernel's, so a conversion with Q8 projections (safetensors, NVFP4) can write other
  tokens than the build before; the GGUF conversions have no such projection and write the same
  ones. Turing and Volta cards keep their routes.
- **One call for a step's sequences.** With several requests, a layer's one-token parts take a Q8,
  BF16 or GGUF projection in one call, which reads the weights once instead of once a sequence, and
  their convolutions and recurrences run as one launch, each on its sequence's state. More than
  eight sequences take such a projection in calls of up to 16 columns (Q8, BF16) or 64 (GGUF).
- **NVFP4 experts beside the read-ahead.** In a call of one token the tensor-core expert kernels
  copy their rows to shared memory whole cache lines at a time, which is the faster read beside the
  lanes (404.1 against 393.3 tok/s on an RTX 5090) and the slower one without them.
- **Host and disk experts.** A call of one token copies its missing experts with the step's own
  copy kernel and reads ahead beside the wait for them. A wider call copies with the copy engine
  and reads nothing ahead: with the lanes in every call, MTP rounds lost 0.6% on
  Qwen3.8-Flash-Next, and with them in calls of two tokens two requests lost 1.4% there
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/flash-performance.html#weight-read-ahead)). Latent experts keep the copy engine in
  every call and read nothing ahead beside their misses ([Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#run)).

One request, the chat and server of [the RTX 5090 section](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-5090), each card at its
default power limit, the build before and this one in turn, tok/s of the first and the second turn
(CUDA 13.4, the build for `75;80;86;89;120a`, 2026-12-07):

| Card | Model | Drafts | Before | Now |
|---|---|---|---:|---:|
| RTX 5090 | NVFP4 conversion, HC8 | none | 322.9 / 322.2 | 377.8 / 375.2 |
|  |  | automatic MTP | 487.3 / 474.6 | 517.0 / 477.1 |
|  | UD-IQ4_XS | none | 308.3 / 306.4 | 348.5 / 347.1 |
|  |  | automatic MTP | 453.4 / 445.2 | 468.3 / 474.9 |
| RTX 4090 | NVFP4 conversion, HC8 | none | 196.3 / 196.1 | 228.0 / 227.7 |
|  |  | automatic MTP | 332.6 / 300.6 | 322.9 / 322.3 |
|  | UD-IQ4_XS | none | 210.4 / 210.1 | 240.1 / 239.7 |
|  |  | automatic MTP | 345.0 / 310.6 | 350.0 / 314.1 |
|  | GSQ-RCO IQ2_S | none | 232.8 / 232.6 | 274.6 / 274.2 |
|  |  | automatic MTP | 365.1 / 347.1 | 383.2 / 363.3 |
| RTX 3090 | NVFP4 conversion, HC8 | none | 147.4 / 147.4 | 159.4 / 159.2 |
|  |  | automatic MTP | 223.6 / 204.1 | 242.5 / 227.1 |
|  | GSQ-RCO IQ2_S | none | 182.8 / 182.6 | 183.1 / 182.9 |
|  |  | automatic MTP | 260.3 / 240.0 | 260.6 / 239.9 |

The cards: an RTX 5090 at 575 W (driver 620.70.06, EPYC 9654, a host that other tenants load), an
RTX 4090 at 450 W (driver 615.71.09, Core i7-14700KF) and an RTX 3090 at 350 W (driver 615.71.10,
EPYC 7452). The UD-IQ4_XS rounds with drafts on the RTX 5090 varied between passes: 433.1 / 443.8
and 453.4 / 445.2 before, 475.0 / 470.9 and 468.3 / 474.9 now. The GGUF conversions wrote the
tokens of the build before in every run. The NVFP4 conversion wrote other tokens, and with drafts
on the RTX 4090 its first turn was 2.9% slower and its second 7.4% faster. An RTX 3090 reads
nothing ahead: its NVFP4 gain is the Q8 projections', and its GGUF conversions decode one request
as before.

Every KV format, one request without drafts, tok/s of the first turn before and now:

| `--kv-dtype` | RTX 5090, NVFP4 HC8 | RTX 4090, UD-IQ4_XS | RTX 3090, GSQ-RCO IQ2_S |
|---|---:|---:|---:|
| `fp16` | 318.5 → 370.8 | 209.0 → 238.2 | 180.2 → 180.0 |
| `bf16p` | 316.4 → 369.0 | 208.4 → 237.1 | 179.9 → 180.7 |
| `int8` | 320.8 → 375.1 | 210.0 → 239.6 | 181.8 → 182.0 |
| `fp8` | 321.9 → 376.8 | 210.6 → 240.1 | 181.8 → 181.7 |
| `rk8v4` | 320.4 → 374.4 | 210.0 → 239.4 | 181.6 → 182.1 |
| `k8v4` | 322.0 → 376.5 | 209.1 → 238.6 | 180.3 → 180.6 |
| `nvfp4` | 321.5 → 376.2 | 208.2 → 237.7 | 179.8 → 179.7 |
| `rk4v4` | 319.5 → 373.8 | 209.6 → 239.1 | 181.2 → 181.4 |
| `rk4v4-e8` | 319.8 → 374.0 | 209.5 → 239.0 | 181.0 → 181.1 |
| `rk2v4-e8` | 314.2 → 365.5 | 207.7 → 237.0 | 179.4 → 179.5 |

Parallel requests without drafts (`--kv-dtype int8`, 256 tokens each, the steady tok/s of all
requests together, the second of two passes):

| Requests | RTX 5090, NVFP4 HC8 | RTX 4090, UD-IQ4_XS | RTX 3090, GSQ-RCO IQ2_S |
|---:|---:|---:|---:|
| 1 | 307.1 → 362.9 | 201.6 → 230.0 | 181.7 → 182.4 |
| 2 | 337.9 → 448.1 | 287.9 → 312.4 | 256.0 → 264.6 |
| 4 | 421.5 → 604.1 | 409.0 → 415.0 | 343.7 → 363.7 |
| 8 | 488.6 → 767.7 | 528.7 → 544.7 | 410.8 → 446.6 |
| 16 | 450.4 → 807.7 | | |
| 32 | 519.0 → 975.3 | | |

A prompt of 6,500 tokens before the two turns (192 tokens a turn, with logprobs): UD-IQ4_XS decoded
at 290.9 / 291.2 tok/s before and 325.1 / 324.7 now on the RTX 5090 and at 201.1 / 201.0 and
227.6 / 227.3 on the RTX 4090, GSQ-RCO IQ2_S at 173.8 / 174.0 and 174.3 / 174.4 on the RTX 3090,
each with the tokens and the logprobs of the build before. The NVFP4 conversion decoded at 303.0 /
302.6 and 349.1 / 348.7 on the RTX 5090 and at 188.7 / 188.2 and 214.8 / 214.6 on the RTX 4090; its
first turn kept the earlier build's first 102 and 96 tokens, with logprobs up to 0.17 and 0.15
apart.

Host and disk experts on an RTX 5090 at 600 W (driver 595.91.07, Ryzen 7 7700), one request, tok/s
of the first and the second turn:

| Model | Experts | Drafts | Before | Now |
|---|---|---|---:|---:|
| UD-IQ4_XS | host | none | 267.4 / 267.4 | 289.1 / 288.7 |
|  |  | automatic MTP | 445.5 / 427.3 | 444.6 / 426.5 |
|  | disk | none | 237.5 / 235.8 | 267.2 / 266.7 |
| NVFP4 conversion, HC8 | host | none | 268.4 / 268.8 | 303.0 / 302.4 |
|  |  | automatic MTP | 446.6 / 425.2 | 461.5 / 400.5 |

Rounds with drafts verify in calls of several tokens, which read nothing ahead beside their misses.
The UD-IQ4_XS answers had the tokens of the build before. The NVFP4 conversion wrote other tokens,
and in its second turn with drafts 50.4% of them were accepted against 54.6%, 5.8% slower. With 16
slots (`--kv-dtype int8`, without drafts) UD-IQ4_XS with host experts ran at 220.7, 343.1, 523.9
and 685.8 tok/s for 1, 2, 4 and 8 requests before and at 237.9, 343.6, 541.3 and 718.5 now. After
the 6,500-token prompt it decoded at 253.5 / 254.8 before and 272.7 / 274.6 now, with the tokens
and the logprobs of the build before. `ninfer-perplexity` on the first 40 KB of `wikitext/00.txt`
(9,234 tokens, INT8 KV) gives 6.504584 for UD-IQ4_XS with host experts and with disk experts, the
value before.

Two RTX 5090s at 575 W each (driver 620.70.06, EPYC 9755), one request without drafts, tok/s of
the first and the second turn:

| Model | Devices | Before | Now |
|---|---|---:|---:|
| UD-IQ4_XS | pipeline stages (`--devices 0,1`) | 312.2 / 311.6 | 353.9 / 352.4 |
|  | tensor parallelism | 325.8 / 325.1 | 326.8 / 325.3 |
| NVFP4 conversion, HC8 | pipeline stages | 326.5 / 325.6 | 380.2 / 378.7 |
|  | tensor parallelism | 289.4 / 288.7 | 297.4 / 296.5 |

Tensor parallelism reads nothing ahead; the NVFP4 conversion's gain there is the Q8 projections'.
With 16 slots, UD-IQ4_XS ran 1, 2, 4 and 8 requests (256 tokens each, one pass) at 310.9, 425.8,
599.0 and 735.3 tok/s before and at 351.5, 467.6, 631.4 and 786.7 now in pipeline stages, and at
324.3, 259.6, 429.9 and 628.5 before and 325.9, 266.3, 484.8 and 748.7 now under tensor
parallelism, where a step of several sequences runs outside the decode graphs and two requests
are slower than one.

Not measured: host experts on a 24 GB card that reads ahead, a Blackwell card other than the RTX
5090, a card whose L2 cache holds between 6 and 72 MiB, and several devices with host experts.

## Prompt attention on tensor cores

A prompt call of more than eight tokens attends on tensor cores or on the SIMT kernel by the
cache's storage and the card's generation, as the sparse-attention kernel measured both at eight
query heads per KV head (two KV heads, 1,024 queries over 2,051 positions, the median of 20 runs
each). SIMT time over tensor-core time, above 1 where tensor cores are faster:

| Storage | RTX 3090 | RTX 5080 | RTX 2080 Ti |
|---|---|---|---|
| `bf16` | 2.26 | 2.59 | 0.28 |
| `fp16` | 1.37 | 1.51 | 1.34 |
| `bf16p` | 1.12 | 1.03 | 0.23 |
| `int8`, `rk8v4`, `fp8`, `k8v4`, `nvfp4` | 0.84-0.89 | 0.78-0.86 | 1.21-1.36 |
| `rk4v4`, `rk4v4-e8`, `rk2v4-e8` | 0.82-0.84 | 0.74-0.78 | 1.17-1.24 |

Ampere and Blackwell cards take tensor cores for `bf16`, `fp16` and `bf16p`; Turing cards for every
storage that the kernel decodes to FP16 tiles (all but `bf16` and `bf16p`, whose BF16 MMAs Turing
emulates). Volta emulates every MMA and keeps the SIMT kernel. The RTX 5080's `bf16p` margin is 3%.

For `int8` (the rows above decode it to FP16 tiles) Ampere, Ada and Blackwell cards run a kernel of
its own, whose s8 tensor-core products read the codes as the cache stores them: a score is the exact
integer product of the key's codes with three 8-bit digits of the rotated query, and an output sums
the value codes against the probabilities in the same form. Milliseconds of a call of 1,024 queries
at two KV heads of eight query heads (Qwen4-35B-A3B; twelve for Qwen3.8-Flash-Next), the kernel that
ran before and this one, the median of 24 runs:

| Selected positions from | RTX 3090, 8 query heads | RTX 3090, 12 | RTX 4090, 8 | RTX 4090, 12 |
|---:|---:|---:|---:|---:|
| 8,192 | 6.59 → 1.53 | 9.27 → 1.67 | 2.91 → 0.78 | 3.67 → 0.80 |
| 196,608 | 6.78 → 2.20 | 9.26 → 2.29 | 2.84 → 0.82 | 3.73 → 0.90 |
| 1,000,000 | 6.84 → 2.48 | 9.29 → 2.54 | 2.92 → 1.87 | 4.16 → 1.90 |

The hyper-connection reads of more than eight tokens also run in launches of their own on those
cards: one normalizes the stack and takes the inject rows, the next multiplies by the down matrix
(one cuBLAS product past 128 tokens), and the last multiplies by the up matrix and mixes the streams,
all three without writing the normalized stack or the gate logits in FP32 between them. A prompt
chunk's MLP output enters the stack inside the next layer's first read. One read of Q8_0 down and up
matrices took, in microseconds before and after:

| Tokens | RTX 3090, hidden 2048 | RTX 3090, 2560 | RTX 4090, 2048 | RTX 4090, 2560 |
|---:|---:|---:|---:|---:|
| 64 | 74 → 57 | 89 → 65 | 45 → 31 | 50 → 40 |
| 1,024 | 497 → 390 | 711 → 597 | 300 → 172 | 410 → 237 |
| 2,048 | 880 → 747 | 1294 → 1089 | 663 → 408 | 888 → 571 |

At dense Qwen4's hidden size of 5120 the RTX 4090 gains too (1,024 tokens: 1098 → 899), and the
RTX 30 series keeps the cuBLAS form beyond 256 tokens, where the new one was 1-5% slower.

Prompt speed of one request with both, tokens/s, in parentheses the release of 2026-12-15:
`ninfer-serve --kv-dtype int8 --max-context 262144 --spec mtp --draft-tokens 2`, UD-IQ4_XS on the
GPU, the IQ4 n-gram table in RAM, the mean of two runs.

| Prompt tokens | RTX 3090 | RTX PRO 4500 Blackwell |
|---:|---:|---:|
| 2,955 | 5,734 (4,644) | 8,429 (6,547) |
| 28,647 | 6,103 (4,512) | 9,143 (6,469) |
| 131,302 | 5,679 (4,272) | 8,656 (6,224) |

A decode round takes as long as before (8.4-9.4 ms on the RTX 3090, 7.0-7.7 ms on the RTX PRO 4500).
The answers are not the earlier ones word for word, because the prompt's sums round in another
order. The quality does not change: on an RTX 4090 the mean NLL of the first 1,150,000 bytes of
enwik8 is 1.429925 (1.430436 with the earlier kernels) in windows of 8,192 tokens and 1.395699
(1.395268) in windows of 65,536.

## Prompt steps of one sequence

With one sequence (`--max-concurrency 1`), every expert and the KV on one GPU and no
`--prefill-chunk`, the Engine runs a prompt in steps of 4,096 tokens, or 2,048, where the step's
larger activations and workspace leave 384 MiB of device memory beside the snapshots; otherwise in
steps of 1,024. The startup line names the step. Prompt tok/s of Qwen4-35B-A3B UD-IQ4_XS with INT8
KV by the prompt's length, and the device workspace of a step, 2026-12-15:

| Step | RTX 3090: 2,953 tokens | 30,831 | 117,275 | RTX PRO 4500 (200 W): 2,953 | 30,831 | 117,275 | Workspace |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4,963 | 5,174 | 4,946 | 8,279 | 9,179 | 8,705 | 929 MiB |
| 2,048 | 5,490 | 6,043 | 5,804 | 8,457 | 9,538 | 9,082 | 1,104 MiB |
| 4,096 | 5,935 | 6,518 | 6,257 | 8,681 | 9,511 | 9,136 | 1,455 MiB |

On an RTX 4090 (450 W), on the CPUs of its NUMA node, a server with MTP, the context cache and
`--max-context 131072` read prompts of 2,109, 24,457 and 65,301 tokens at these prompt tok/s, two
runs each:

| Step | 2,109 tokens | 24,457 | 65,301 |
|---:|---:|---:|---:|
| 1,024 | 8,909-8,983 | 10,483-10,493 | 10,573-10,590 |
| 4,096 | 10,160-10,198 | 12,692-12,717 | 12,896-12,942 |

The wider step left 438 MiB of device memory free instead of 968, and the server started in 7.7 s
instead of 6.6. A step of another width rounds differently, as `--prefill-chunk` does, so an answer
can take other words.

Steps stay at 1,024 tokens:

- for several sequences, since a wider one holds the decoding ones back for longer
  ([below](#prompt-steps-beside-decoding-requests));
- where the sparse-attention KV [streams](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#streamed-sparse-attention-kv) from
  host memory, whose device pools the wider step shrinks: at `--max-context 262144` on the RTX 4090,
  steps of 4,096 read the same prompts at 8,276-8,344, 9,864-9,890 and 9,898-9,914 tok/s against
  8,508-8,892, 10,322-10,325 and 10,196;
- with experts in host memory: on the RTX 3090 with 11,600 MiB of device memory, steps of 2,048 ran
  prompts 3% faster and steps of 4,096 up to 12% slower.

### Prompt steps beside decoding requests

`--prefill-chunk` gives several sequences a wider step. An arriving prompt then gets its first token
sooner, and the requests that decode wait longer for each step. On an RTX 4090 (450 W) with
`--max-concurrency 4 --max-context 32768`, INT8 KV and the automatic drafts, three requests decoded
while six prompts of 8,257 tokens arrived one after another; then four prompts of 7,450 tokens
arrived together at an idle server. December 16, 2026, the lowest and highest of one to four runs:

| Artifact | Chunk | First token of an arriving prompt | Gap between a decoding request's events, mean | 99th percentile | Four prompts together |
|---|---:|---:|---:|---:|---:|
| UD-IQ4_XS, no room for a [span](https://iamwavecut.github.io/ninfer-all/docs/flash-execution.html#execution) | 1,024 | 1,594-1,662 ms | 17.6-18.4 ms | 105-106 ms | 3.72-3.98 s |
| | 2,048 | 1,380-1,430 ms | 17.1-18.4 ms | 170-172 ms | 3.33-3.38 s |
| | 4,096 | 1,103-1,113 ms | 18.8-18.9 ms | 309-310 ms | 3.14-3.73 s |
| [MACaQ-R 3bit](https://huggingface.co/WaveCut/Qwen4-35B-A3B-MACaQ-R-3bit-NInfer-all), spans of eight chunks | 1,024 | 1,378-1,474 ms | 18.5-20.2 ms | 190-194 ms | 2.93-2.95 s |
| | 2,048 | 1,080 ms | 19.5 ms | 328 ms | 2.88 s |
| | 4,096 | 930 ms | 20.7 ms | 580 ms | 2.82 s |

A span computes its chunks' experts together, so where one fits, prompts that arrive together gain
at most 4% from a wider chunk, and the span takes more memory: 1.1, 2.2 and 4.4 GiB for MACaQ-R.
At `--max-context 140032` UD-IQ4_XS with `--prefill-chunk 2048` had no memory left for the drafts'
CUDA Graphs on this card, and the server started without drafts.

## Streamed KV with tensor parallelism

With Qwen4-35B-A3B on two tensor-parallel devices, the default (`--kv-resident auto`)
and `--kv-resident all` keep KV resident as before. An explicit smaller position
budget enables the same sparse-attention streaming algorithm as on one device.
Each rank owns its own host backing, block map and resident pool for its local KV
heads. The head rank also sizes its staging buffer for the unsharded MTP block.
The budget counts positions represented by the pool, not a fixed suffix of the
context. It rounds up to a complete block and to the minimum for the verification
width; if the rounded budget covers the entire context, KV stays resident.

The initial TP streaming policy requires INT8 KV, one sequence, device-resident
experts, and ordinary decode or MTP with up to 15 draft tokens. Masked drafters,
lookup drafting, sampled drafts, latent experts and loop adapters are not
supported in this mode. Flash-Next TP streaming is not enabled because its model geometry and weights have not been qualified on this path.
The existing single-device behavior remains unchanged. As with other streamed
KV paths, branches use the existing snapshot fallback rather than packed branch
attention. Restore and reset invalidate each rank's resident map and staging tag.
This is a memory-placement tradeoff: host backing and temporary prompt staging
also consume memory, and a smaller device pool need not improve throughput.

For example, on a suitable A3B artifact:

```sh
ninfer-serve MODEL.ninfer --devices 0,1 --tensor-parallel \
  --expert-residency device --max-context 65536 --max-concurrency 1 \
  --kv-dtype int8 --kv-resident 16384 --spec mtp --draft-tokens 2
```
