# Qwen3.5 model reference

This reference describes the Qwen3.5 Dense and MoE mathematics implemented by NInfer, including
Text, MTP, Vision and their state semantics. The Qwen3.6 and Qwen3.8 releases used by the official
artifacts are instances of these architectures. Their release names do not choose another graph.

[Engine architecture](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html) defines ownership and execution;
[artifact container](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html) defines stored objects and bindings;
[weight conversion](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html) explains source mapping and recipes.

## Architecture and configuration

The architecture registry recognizes these Text config pairs:

| `architectures[0]` | `model_type` | Feed-forward block |
|---|---|---|
| `Qwen3_5ForCausalLM` | `qwen3_5_text` | Dense SwiGLU |
| `Qwen3_5MoeForCausalLM` | `qwen3_5_moe_text` | Routed SwiGLU experts and a gated shared expert |

Code fixes the pre-norm residual order, gated GQA, zero-centered Text norms, GDN recurrence,
interleaved partial MRoPE, FFN mathematics and component relationships. Config supplies instance
dimensions and layer choices. It does not describe a graph of arbitrary operators.

[`config.cpp`](../../src/models/qwen3_5/config.cpp) defines the exact fields and validation.
Their responsibilities are:

| Config facts | Meaning |
|---|---|
| `hidden_size`, `vocab_size`, `num_hidden_layers`, `max_position_embeddings` | Mathematical extents |
| `layer_types` | One `full_attention` or `linear_attention` entry per Text block |
| `tie_word_embeddings`, `rms_norm_eps` | Training relationship and normalization constant |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | GQA dimensions; also used by MTP |
| `rope_parameters` | Theta, partial rotary factor and three interleaved MRoPE sections |
| `linear_num_*_heads`, `linear_*_head_dim`, `linear_conv_kernel_dim` | GDN heads, state dimensions and convolution width |
| `intermediate_size` | Dense FFN width |
| `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size` | MoE dimensions |

Projection widths, compact attention/GDN layer indices, rotary dimensions and parameter shapes are
derived. The converter expands source shorthand such as a full-attention interval into the explicit
`layer_types` array. Source dtype, quantization metadata, checkpoint name and training-only fields
do not become mathematical config.

Text is required. Optional components target `text` and supply their private data:

- Vision supplies tower dimensions and patch/merge geometry. Its output width comes from Text.
- MTP identifies `Qwen3_5MTP` or `Qwen3_5MoeMTP`. The single-layer predictor inherits Text's
  attention, RoPE and FFN geometry and shares its embedding/output semantics.
- DFlash/DFlash2 supply private draft dimensions, attention pattern, conditioning taps and their
  algorithm parameters. See [DFlash](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html).

Only selected components are semantically bound and materialized. A model's weights and config
remain immutable after loading; request capacity, concurrency, KV codecs and graph profiles are
runtime choices.

### Current official geometries

These are useful workload points, rather than a second config registry:

| Quantity | 27B Dense | 35B-A3B MoE |
|---|---:|---:|
| Hidden width H | 5120 | 2048 |
| Text layers | 64 | 40 |
| Full attention / GDN layers | 16 / 48 | 10 / 30 |
| Q heads / KV heads / head dimension | 24 / 4 / 256 | 16 / 2 / 256 |
| GDN key heads / value heads | 16 / 48 | 16 / 32 |
| GDN key/value head dimension | 128 / 128 | 128 / 128 |
| GDN convolution width | 4 | 4 |
| Dense intermediate width | 17408 | — |
| Routed experts / selected per token | — | 256 / 8 |
| Routed / shared intermediate width | — | 512 / 512 |
| Embedding/output matrix rows | 248320 | 248320 |
| Position capacity | 262144 | 262144 |

Both use `rms_norm_eps=1e-6`, `rope_theta=1e7`, `partial_rotary_factor=0.25` and
`mrope_section=[11,11,10]`. Their full-attention layers occur at indices `3,7,...`; that pattern is
stored in config. Both have untied embedding and output matrices. Qwen3.6-27B and Qwen3.8-27B share
this Dense geometry, while training results, representations and frontend semantics can differ.

Config parsing accepts structural variation. Actual execution remains bounded by implemented
Ops: the current fused input projections have explicit Dense/MoE shapes, GDN uses the implemented
128-dimensional recurrence, and the native sparse-MoE path uses 256 experts with top-8 routing by default.
The current multimodal RoPE entry requires the implemented interleaved axis mapping. These checks
belong to the relevant consumers; parsing a config is not a promise to execute every size.

## Logical parameters and physical bindings

[`load/`](../../src/models/qwen3_5/load/) expands the selected config into parameter names, shapes
and mathematical input Uses. The converter's
[`qwen3_5.py`](../../tools/convert/qwen3_5.py) maps source tensors into the same roles.

The main namespaces are `text/`, `vision/`, `mtp/`, `dflash/`, `dflash2/` and the optional
`proposal/`. Text block `i` contains `text/layers/i/attention/...` or `.../gdn/...`, plus its Dense
`mlp/...` or `moe/...` parameters. A projection such as `attention/query` has logical shape
`[num_attention_heads * head_dim, H]` and a Use at `text/layers/i/mixer_input`.

Bindings describe the logical values in physical parents. They can use complete objects,
consecutive regions or several ordered parts. The source `q_proj` stores each head's Q rows next
to that head's gate rows; source mapping extracts those rows into separate logical projections.
A simple split at the middle of the source matrix would change the model.

The Dense groupwise attention recipe packs Q/K into Q4 and gate/V into Q5. A supported FP8 or NVFP4
recipe can pack their union into one parent. The same four logical roles then become either the
two-weight or one-weight native fused call. Dense gate/up and MoE expert banks follow their finite
packing and execution rules. [Storage layouts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html#10-logical-views-and-native-operands)
describes the difference between logical views and native operand restrictions.

`tie_word_embeddings` records a training relationship; bindings choose whether physical data is
shared. MTP and draft components reference Text's embedding/head rather than introduce private
copies by default. Shared weights keep independent Uses and activation permissions. The stored
NVFP4 weight divisor belongs to its parent; an activation divisor belongs to a mathematical input.

### Ada FP8 prefill

On an [sm_89 build with FP8 enabled](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#ada-fp8-89), `--ada-fp8` keeps the
artifact's A8 activation permissions on Ada ranks. It applies to registered
`FP8_E4M3FN_ROW_BF16` projections in the Qwen3.5 family. The projection uses A16 below its
measured token widths. Unregistered tensor-parallel shapes use A16 on Ada. A Blackwell
rank keeps its own schedules. This option changes activation rounding and can change output.
See [quality and throughput](https://iamwavecut.github.io/ninfer-all/docs/performance/rtx-4090-fp8-a8-2026-11.html).

Two separate options combine normalization and activation quantization on eligible projections.
`--fp8-fuse-rmsnorm` covers the attention input and MLP gate/up projections.
`--fp8-fuse-gated-norm` covers the GDN output projection. Both default to off.

## Text block mathematics

In the formulas below, activations are written with feature dimensions first and token columns
last. H is hidden width, D is an attention head dimension, and T is the current token extent.
The two Text norm forms are:

```text
offset_rmsnorm(x,w) = (1 + w) * x / sqrt(mean(x^2) + eps)
plain_rmsnorm(x,w)  =       w  * x / sqrt(mean(x^2) + eps)
```

Text/MTP input, post-attention, final, stem and Q/K norms use the offset form. GDN's internal
output norm uses the plain form. Vision uses LayerNorm with weight and bias.

Every Text block follows:

```text
h = offset_rmsnorm(x, input_norm)
x = x + mixer(h)
h = offset_rmsnorm(x, post_attention_norm)
x = x + ffn(h)
```

The mixer is gated GQA or GDN according to `layer_types`. Dense FFN is
`down(SiLU(gate(h)) * up(h))`; MoE is defined below. Text/MTP projections and GDN convolution are
bias-free. Fusion may combine projection, activation, normalization and residual work while
preserving the declared mathematical and observable precision boundaries.

### Residual edits

LoRA adapters and control vectors ([serving](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors),
`frontend/steering.h`) edit the residual at its write sites: the token embedding, and each layer's
mixer and FFN outputs. A direction adapter e with unit direction u_e turns a site's write o into
`o - k_e * u_e * (u_e^T o)`, with `k_e` the request's scale times the adapter's factor at that site,
every adapter measuring the same o. After layer l's FFN write the control vectors' sum for l is
added. `ops::steer_residual` applies both in FP32 on the BF16 residual: a Measure step records
`u_e^T x` before a write, and the Write step after it removes `k_e * u_e * (u_e^T x - measure)` and
adds the vector, so the fused residual additions stay as they are; the embedding, which has no
earlier residual, takes the removal directly. Each column reads its request's
scales from the row of its lane, written at admission. The MTP and DFlash drafters run unedited.

### Gated full attention

```text
q    = query(h)
gate = gate_projection(h)
k    = key(h)
v    = value(h)

q = offset_rmsnorm(q, query_norm)
k = offset_rmsnorm(k, key_norm)
q, k = partial_interleaved_mrope(q, k)
a = causal_gqa(q, k, v, scale=1/sqrt(D))
y = output(a * sigmoid(gate))
```

Q and gate have one D-dimensional vector per query head. K and V have one per KV head, with each
KV head serving a consecutive group of query heads. The gate is neither normalized nor rotated.
The logical cached values are normalized/rotated K and projected V. Prefill appends a chunk and
uses causal attention; decode appends one column and attends over the visible prefix.

Paging and KV quantization are storage choices. Their contracts are
[`kv_cache_append.h`](../../include/ninfer/ops/kv_cache_append.h),
[`softmax_attention.h`](../../include/ninfer/ops/softmax_attention.h) and
[paged KV cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/paged-kv-cache.html).

### Gated DeltaNet

Normalized input produces Q, K, V, output gate Z and per-value-head A/B projections. Only Q/K/V
pass through depthwise causal convolution and SiLU. The convolution retains the preceding
`linear_conv_kernel_dim - 1` projected columns. GDN has no RoPE or position-ID input.

For value head j, use Q/K head `j // (value_heads / key_heads)`. Let the recurrent state be
`S[Dv,Dk]`. One token performs:

```text
g     = -exp(A_log) * softplus(a + dt_bias)
alpha = exp(g)
beta  = sigmoid(b)
k     = k / sqrt(sum(k^2) + 1e-6)
q     = q / sqrt(sum(q^2) + 1e-6)
Sbar  = alpha * S
u     = beta * (v - Sbar @ k)
S     = Sbar + u outer k
o     = (S @ q) * (1/sqrt(Dk))
y     = out_projection(plain_rmsnorm(o, gdn_norm) * SiLU(z))
```

The delta error uses the already-decayed state. GDN controls and recurrent state are FP32. The Op
receives raw BF16 q/k; normalization precision and the chunked/recurrent implementation are private
to its qualified route. Large prefill can use parallel state passing, while decode uses recurrence.

Ordinary decode updates the lane's current state. Speculative verification leaves persistent state
unchanged and writes convolution and recurrent records. After output resolution, one Fold applies
the committed prefix of that recorded physical block. The projection/convolution/record fusion
remains in the model's finite execution choices. [ReplaySSM](https://iamwavecut.github.io/ninfer-all/docs/maintainer/replayssm-gdn.html) defines the record
and commit semantics, including their numerical boundary.

### Sparse MoE

For token h, with E routed experts and K selected experts:

```text
router_probs = softmax(W_router h)
(values, ids) = topk(router_probs, K)
routing_weight = values / sum(values)

y_e = W_down[e](SiLU(W_gate[e] h) * (W_up[e] h))
y_routed = sum(routing_weight[e] * y_e for e in ids)
shared = W_shared_down(SiLU(W_shared_gate h) * (W_shared_up h))
y = y_routed + sigmoid(W_shared_score h) * shared
```

The shared expert always executes and is outside top-k. Logical expert id e identifies router row e
and the corresponding expert matrices. Physical bank ordering and fused dispatch preserve that
relationship. Router loss coefficients and training-only outputs add no inference term.

The [experimental `--experts-per-token` option](https://iamwavecut.github.io/ninfer-all/docs/options.html#experimental-moe-routing) sets K
from 1 to 16 for the text layers and the MoE MTP block. At K=8 the router uses its fixed sorting
network. For other values a warp merges 32 sorted lists, and single-token calls use the Small-T
expert products. Grouped prefill sizes its assignments for K and keeps enough space for the
FP32 reduction even when K is small. The selected weights sum to one unless
`--expert-token-alpha` keeps the denominator of the trained eight routes. The shared gate stays
independent. The same choice applies to resident experts, tensor-parallel shares and streamed
experts, including the CPU share of misses.


#### Routed expert residency

`--expert-residency device` retains the fused resident SparseMoe path. `host` retains the native
routed banks in pinned memory. `disk` leaves them in the artifact and records file extents for
each expert plane. Both offload modes use the common `core/expert_delivery` byte transport; disk
reads may stripe over a drive mirror or land in device memory directly
([disk expert reads](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html)).
Shared experts and router weights remain resident and keep the same gated SwiGLU mathematics.
Dense Qwen models reject host/disk expert residency. Host planes the pinned block cannot hold
(`Residency::PinnedOrFiles`: `--expert-host-mib`, the available memory, or on Windows and WSL2 the
GPU's shared memory segment) keep file extents, as disk planes do. A routing profile
(`--expert-profile`) chooses which experts the block holds (`models/expert_pinning.h`).

A Qwen slot has aliases for gate/up codes, high bits, scales and NVFP4 divisors, followed by the
same down planes. RowSplit Q4/Q5/Q6 use group-64 FP16 scales; Q8 uses group-32 scales. Q5/Q6 high
planes have independent strides. NVFP4 preserves whole 128-row swizzled scale tiles and each
source matrix's divisor. Delivery copies stored bytes without re-encoding. Disk sources can span
multiple objects and part files. Host sources currently require one contiguous span per plane;
a fragmented host plane is rejected rather than assembled into a second RAM bank.

Each Program owns one delivery service per pipeline rank, separate from the immutable Model sources.
Every SparseMoe call makes one delivery request for its layer. The service splits the call's routes
into experts the persistent cache holds and the rest. A host worker copies the rest of a narrow call
into cache slots, and the rest of a wide call into a whole-layer bank laid out like the resident
bank (expert e of each plane at a fixed stride), with one host copy per run of consecutive experts
within one pinned allocation. Two banks let the next layer of a wide call (half the layer's experts
or more: a prompt slice, a wide verification) arrive while the current layer computes; one bank
remains where memory is short. A wide call that comes with the CPU's operands (a decode or
verification call on the Small-T arithmetic, a round of many requests) does not bring in the next
layer: that layer's misses are split between the CPU and the bus by the measured times instead of
the whole layer crossing the bus.

Calls below the codec's prefill frontier (compiled at 47 columns for Q4/Q5 and Q4/Q6, 20 for Q8 and
13 for NVFP4; a device profile may move it, see [SparseMoe policy
keys](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#sparsemoe-policy-keys)) route, run the cached pairs and the shared
expert while the rest arrive, then run the delivered pairs; both phases write per-rank FP32 products
that one rank-order sum reduces, adds to the residual and rounds to BF16. This is the resident
Small-T arithmetic; the Op test holds the streamed Q4/Q5, Q4/Q6 and Q8 outputs to the resident bits
at every tested call width. A decode or verification call of 47 to 64 columns (up to 64 requests)
whose experts can miss (the cache has fewer slots than the experts delivered to its device) takes
the same arithmetic past the frontier, NVFP4 excepted: its router scores each token as a call of at
most 46 tokens does, so the cached pairs start while the rest arrive and the CPU may take a share,
as below. Such a call's bits differ from a resident call of the same width, which takes the prefill
route; host and disk experts give the same bits. Wider calls, prompt calls past the frontier and
calls of experts the cache holds whole take the resident grouped prefill route with per-expert raw
pointer addressing, after one delivery request per bounded native slice (up to 4096 token rows)
covers every selected expert. NVFP4 keeps its admitted W4A4 path. Grouped streaming does not take
the resident adaptive narrow-job shortcut; it takes the same frontier and tile width as resident
calls, so both run the same arithmetic. No routes are dropped or renormalized, and no weights are
re-encoded.

The persistent cache (`--expert-cache-mib`, default: what is free after startup) holds the experts
that decode and verification route most, by the expert tier every MoE family with host or disk
experts shares (`core/expert_tier`; [the expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)):
a narrow call's miss takes a free slot, or the slot of the coldest expert the call does not route
when its routes beat that expert's, and every four decode passes a round swaps the most routed
missing experts in, copied behind the calls. A routing profile (`--expert-profile`, else the
built-in one of the model family where the build has one) fills the slots at startup. On one
device the CPU computes a share of the misses of a call on the Small-T arithmetic, narrow or wide,
from their host bytes (a disk expert's read for the call) while the GPU runs the cached experts and
the copies arrive (`ops/sparse_moe/streamed_cpu`, `--expert-dma-share`, by default the split whose copies and CPU
products end soonest by earlier calls' times): each product row is the streamed d3/d4 kernels' warp
arithmetic reproduced lane by lane (fused multiply-adds in lane order, the shfl_down tree,
`ops::portable_silu`), so it is the GPU's bit for bit, and a placement kernel puts the rows into
their pairs' slots before the merge. A wide call evicts nothing itself: it promotes its
most routed experts from the bank into free slots by device copies, up to each layer's share of the
cache, and its routes join the tier's counts scaled down to the sum a decode settles to
(`ExpertTier::prompt`), so the first narrow call after it swaps in the experts the prompt calls for
(`ExpertTier::settle`) and a long prompt does not flush the decode working set. `--expert-cache-mib 0` keeps the banks
only. Between prompts the layer banks serve as cache slots (`core/expert_delivery`): once two
passes have run without a wide call, a narrow call's miss that the tier does not admit enters a free
slot of a lent bank, else the slot of its least routed expert the call does not route, and stays
there for later calls; a lent slot hits only in narrow calls, and the next wide call reads its
entries as misses and takes back the bank it fills. A call that routes every expert without
CPU operands also takes back the other bank for prefetch when an earlier pass identified
the next layer. A bank is lent only when its slots number at
least half a layer's experts, so a narrow call always finds a slot it does not route. With automatic
KV, the cache has priority: KV takes the minimum legal runtime (one request's
full context) and the cache takes the remaining memory, because each cached expert saves bus traffic
on every token that routes to it. Explicit KV keeps its requested shape, and a cache that would
consume that reserved runtime is rejected. Delivery allocations are made before final KV capacity
selection. On one device the cache also grows into free KV pages (`core/kv_expert_loan`): the KV
arena is virtual memory, and after startup and after each commit the free pages no reservation
needs, beyond a margin per pool (8,192 tokens or two prompt chunks, whichever is more, plus a
Vision window), are loaned in units of at least 16,384 tokens from the highest free runs; the arena
releases the physical granules that lie entirely inside loaned pages and the cache takes them. A
reservation the free runs cannot cover recalls the lowest loaned pages, the cache first giving back
the bytes of the granules they need, and a model suspend recalls every loan before it copies the
live pages. Host and disk prompts default to 4096-token chunks: each chunk needs nearly every expert
of every layer, so a wider chunk moves the expert bank across the bus fewer times.

MTP has its own MoE source and gets every selected expert through the same full delivery path.
`--mtp-experts-q4` is an explicit exception: its existing load-time Q4/Q6 transcode keeps the MTP
expert bank resident. It does not create a cache-only draft policy or discard missing draft
experts. This combination retains that one layer's VRAM cost.

Delivery tables, banks and cache outlive all captured Graph users. The next request starts after
every consumer of the previous one. Suspendable Programs use the core VMM allocation mechanism:
suspend drains delivery and releases its physical backing, and restore remaps the same virtual
addresses and invalidates the cache before replay. Immutable pinned sources remain alive.
`RuntimeStats.experts` reports token-expert pairs, hits, admissions and transferred bytes, without
startup Graph warm-up deliveries. Transport diagnostics separately count distinct expert requests,
misses, bank reuses, prefetched layers, promotions, evictions, file reads and service time. The
memory summary reports the cache, the banks and table storage.

## Hadamard-rotated checkpoints

Some checkpoints, such as the ternary Bonsai releases, store a projection as `W * diag(s) * H`
per 1024-column block, where `H` is the normalized Sylvester Walsh-Hadamard matrix and `s` a
fixed sign vector per input width. The rotation spreads outliers so the rotated matrix quantizes
well; the product is unchanged when the activation is rotated the same way:

```text
y = W x = (W diag(s) H) (H diag(s) x) = W_r * hadamard_transform(x, s)
```

The artifact marks every such Use with a `hadamard_signs` auxiliary. The residual stream, the
norms, the KV cache, GDN state, Vision and every draft component stay in the primal basis; only
the inputs of rotated projections are transformed, and the model applies the transform where it
can share it:

- the mixer input once for the four attention or GDN input projections, never for the GDN A/B
  control projections, which read the same normalized input unrotated;
- the gated attention and GDN outputs before their output projections;
- the FFN input before gate/up, and SwiGLU's output through `silu_mul_hadamard` before down;
- the final hidden before every target, MTP, DFlash and proposal head call, on a copy where the
  primal hidden is read again (the DFlash2 candidate selector).

A rotated Use anywhere else, including MoE experts, is refused at load time. A token embedding
stored rotated is converted back to the primal basis by the converter.

## GGUF block checkpoints

An artifact converted with `qwen3_8_27b_gguf` stores its text projections, token table, output head
and MTP head in `gguf_*` formats, one ggml type per tensor, so the parts of a fused projection can
differ in type. The execution layer keeps each GGUF part as its own weight
(`ops::GgufProjectionWeights`): the GDN input projection lands q/k/v (output 0) and z (output 1)
rows, the attention projection query, gate, key and value, and parts that are contiguous rows of one
parent run as one product. FFN gate and up run as one `[gate; up]` product when they are one
parent, otherwise the gate writes an FP32 plane that the up product's epilogue multiplies by
`silu`. The MTP layer's projections stay separate unless they join the same way. The GDN output
projection reads its input through the Use's `input_columns` permutation (llama.cpp's tiled value
heads), applied while the activation is quantized.

## Prefill, decode and MTP

Text prefill gathers embedding columns, replaces media placeholders with Vision outputs, and runs
the configured blocks in chunks. It preserves state and positions across chunks. Final offset
RMSNorm and the full output head produce the target distribution. The head writes its FP32 sums
unrounded wherever its format can (BF16, GGUF, row-split Q4/Q5/Q6/Q8/T2, FP8 and NVFP4:
`ops::linear_writes_fp32`), and the step, ordinary-decode, MTP and DFlash verification and scoring
logits hold them, so the sampler, argmax, draft acceptance, logprobs and scoring read no BF16 ties;
proposal heads keep their own choice (`fp32_proposal_logits`). Ordinary decode repeats this
schedule for one new token. CUDA Graph replay uses the same selected model implementation.

A one-column decode pass on one device whose sparse MoE layers keep their experts resident reads
each layer's likeliest experts into L2 ahead of its MoE (`execution/expert_read_ahead`): once a
layer has written the residual, a side stream normalizes it with the next layer's post-attention
norm, scores it with that layer's router and keeps its best experts, which the next layer reads
into L2 beside its mixer. It reads three NVFP4 or five group-wise experts, at most as many as a
quarter of the card's L2 holds and none below two, so an RTX 3090 or RTX A5000 (6 MiB) reads none.
The reads change no value. The decode down products take four hidden rows a block (two in NVFP4
and one in the row-split planes before), sharing each activation load; every row's sum is the
same. Greedy decode of Qwen3.6-35B-A3B without drafts, both orders, the same tokens: on an RTX 5090
NVFP4 went from 399.8 to 407.2-408.2 tok/s and the official group-wise artifact from 400.9-401.3
to 416.3-416.6; on an RTX A5000 (four rows only) the group-wise artifact went from 167.7-168.0 to
169.8-170.4. On the RTX 5090, reading two to six experts ran 410.4, 410.9, 409.9, 409.9 and 407.4
tok/s in NVFP4 against 408.2 reading none, and 415.0, 416.0, 417.4, 418.4 and 414.8 in the
group-wise artifact against 409.8.

A decode or verification pass on one device that runs every layer also reads each layer's other
weights into L2 ahead of the kernels that take them (`models/weight_read_ahead`,
[weight read-ahead](https://iamwavecut.github.io/ninfer-all/docs/qwen4-execution.html#weight-read-ahead)): at a layer's start two lanes beside
the pass's stream read the mixer's output projection, then the router and shared expert of a MoE
layer or the MLP of a dense one, then the next layer's input projections, as far as the L2 cache
holds them. A Blackwell card launches in passes of up to four columns and an earlier card in passes
of one or two; a card whose L2 cache is under 16 MiB, an RTX 3090 among them, launches none. A
dense layer whose MLP is not ggml blocks launches none either: its kernels stream their rows the
whole layer long, and Qwen3.8-27B in NVFP4 decoded at 90.8 tok/s without the lanes and 89.7 with
them on an RTX 5090. The reads change no value. Greedy decode without drafts, the two turns of a
chat, the same tokens in every pair (2026-12-07, each card at its default power limit):

| Card | Model | Before | Now |
|---|---|---:|---:|
| RTX 5090 | Qwen3.6-35B-A3B, NVFP4 | 432.0 / 432.1 | 494.2 / 494.6 |
|  | the same, `--expert-residency host` | 352.2 / 352.4 | 411.4 / 412.0 |
|  | Qwen3.8-27B, GSQ-RCO IQ3_S | 111.7 / 111.6 | 118.7 / 119.5 |
| RTX 4090 | Qwen3.6-35B-A3B, group-wise | 278.7 / 279.0 | 320.6 / 320.9 |
|  | Qwen3.8-27B, GSQ-RCO IQ3_S | 70.5 / 70.5 | 71.5 / 71.4 |
| RTX 3090 | Qwen3.6-35B-A3B, group-wise | 215.8 / 216.7 | 215.4 / 216.4 |

1, 2, 4 and 8 requests without drafts ran 433.7, 671.3, 1,049.0 and 1,461.3 tok/s before and
492.7, 761.6, 1,111.3 and 1,463.3 now on the RTX 5090 (NVFP4), and 278.2, 442.2, 669.5 and 939.6
before and 319.5, 494.9, 670.5 and 942.8 now on the RTX 4090 (group-wise). One request gained in
every KV format: on the RTX 5090 from 13.5% (`bf16p`, 401.1 to 455.4 tok/s) to 14.4% (`fp8`, 433.3
to 495.7), on the RTX 4090 from 13.7% (`bf16p`, 266.0 to 302.5) to 15.6% (`rk4v4`, 278.3 to 321.7).

The one-column GDN and attention output projections of Qwen3.6-35B-A3B (row-split Q8, 2048 rows
by K = 4096, with the residual add) run the decode kernel, which issues all of a row's loads at
once with the arithmetic of the SIMT slab kernel they took before, so the sums keep their bits.
Greedy decode without drafts, both orders, the same tokens: on an RTX 5090 NVFP4 went from
407.4-408.0 to 412.8-414.5 tok/s and the group-wise artifact from 415.8-416.6 to 422.0-422.3; on an
RTX A5000 the group-wise artifact went from 169.7-170.0 to 173.3-173.4.

The BF16 small-T attention partials stage their query rows in 16-byte copies, all issued before
the page IDs are staged (element loads paid one L2 round trip per few elements before the first
key tile could start); the scores are the same. Greedy decode without drafts, both orders, the same
tokens: on an RTX 5090 Qwen3.6-35B-A3B NVFP4 went from 407.9-408.0 to 410.9-411.9 tok/s, its
group-wise artifact from 416.5-416.7 to 420.0-420.9, Ternary Bonsai 2.5 27B from 189.0-189.1 to
189.8-190.0 and the Qwen3.8-27B in IQ3_S from 107.6-107.9 to 107.9-108.0; on an RTX A5000 the
group-wise artifact went from 169.9-170.5 to 171.6-172.0, Bonsai from 77.9-78.0 to 78.1-78.3 and
the 27B ran 46.4-46.5 either way.

The GDN norm and both controls of Qwen3.6-35B-A3B's decode and verification calls (up to 16
columns) run one SIMT kernel: one CTA a head computes the RMS norm of its columns and both control
projections, with no split partials or grid barrier, in place of the split-32 MMA route that did
this before. The norm sums in another order, within the Op's criterion, so the greedy text differs
from the earlier route's. Greedy decode without drafts, both orders, measured before the two
changes above: on an RTX 5090 NVFP4 went from 404.1-407.1 to 417.5-417.7 tok/s and the group-wise
artifact from 416.3-416.6 to 424.6-425.3; on an RTX A5000 the group-wise artifact went from
169.3-169.7 to 172.3-172.4. With three MTP drafts the RTX 5090 ran NVFP4 at 608.0-620.0 tok/s
against 587.7-588.7 (repeats of one setting vary by about 5%).

A prompt chunk whose rows produce no logits (each chunk before the prompt's last, and a scoring
call's chunks before its first scored position) runs its last layer only up to the key/value
append: that layer's attention output, output projection and FFN feed only the head. A short chunk
whose attention takes the small-T route, which appends inside its kernels, still runs that
attention. A chunk runs whole when MTP follows the prompt (the MTP layer takes each row's final
hidden state for its own KV) and when a DFlash feature, a prefix-cache tap or a checkpoint reads
its final hidden state. The appended rows come from the same projections and kernels, so caches,
states and logits keep their bits.

MTP is a one-layer predictor conditioned on a final-normalized target hidden state h_t and the
following token x_(t+1):

```text
e = offset_rmsnorm(composed_embedding(x_(t+1)), pre_fc_norm_embedding)
h = offset_rmsnorm(h_t, pre_fc_norm_hidden)
u = input_projection(concat(e, h))
u = one_gated_attention_block_with_target_ffn(u)
draft_hidden = offset_rmsnorm(u, mtp_final_norm)
draft_logits = target_output_head(draft_hidden)
```

The stem concatenates embedding first, hidden second. MTP has private stem, block, final norm and
KV state. Its attention and Dense/MoE geometry come from Text. It can recursively propose several
tokens using the previous MTP hidden output. A proposal is the argmax of draft_logits; under
`--gumbel-sampling` a sampled row's proposal is its Gumbel-max draw under the keys the target's
verification uses for that position (a proposal head over a vocabulary subset first spreads its
logits over the full vocabulary, with negative infinity elsewhere). A greedy row keeps the argmax
in both modes. A subset head's argmax is taken over the subset, whose rows are in frequency order,
so equal maxima select the more frequent token; the argmax over the spread logits would select the
lower token id and give a greedy request other drafts, so the option draws only the sampled rows
over the spread logits (`proposal_select_sampled`).

For prompt tokens x_0 through x_n and the target's first generated token x_(n+1), MTP prefill uses:

```text
token inputs    = [x_1, x_2, ..., x_n, x_(n+1)]
hidden inputs   = [h_0, h_1, ..., h_(n-1), h_n]
position inputs = [p_0, p_1, ..., p_(n-1), p_n]
```

Tokens shift; hidden states and positions do not. The whole aligned sequence populates MTP KV.
Shifted media placeholders use their corresponding composed Vision embedding columns.
[`mtp_alignment.h`](../../src/models/qwen3_5/program/speculative/mtp_alignment.h) and the prefill
implementation own chunk-boundary and continuation alignment.

An optional proposal head supplies an indexed vocabulary subset for draft prediction. Its row map
converts proposal rows to actual token IDs. Full target verification continues to use the full
output head. Backend selection, draft width and proposal-head choice are fixed at startup.

## Vision and multimodal positions

The current native processor uses 16×16 spatial patches, pairs of frames, and 2×2 spatial merge.
It consumes bytes already acquired by the CLI or server, decodes images/video frames, resizes to
merge-aligned dimensions, normalizes RGB and packs BF16 patch rows. Each row contains
`3 * 2 * 16 * 16 = 1536` values in the defined channel/temporal/spatial order. Images repeat their
frame to supply the temporal pair. Each merged image token covers a 32×32 cell. With
`--vision-max-merged 64`, a 4096×32 image resizes to 2048×32, one row of 64 cells.

The official Vision towers have depth 27, hidden width 1152, intermediate width 4304 and 16 heads
of dimension 72. The learned position table is a 48×48 grid. Patch projection and interpolated
position addition precede the transformer stack. Each block performs:

```text
h = LayerNorm(x)
q, k, v = qkv_projection(h) + bias
q, k = vision_rope(q, k, two_dimensional_patch_positions)
a = segmented_attention(q, k, v)
x = x + output_projection(a) + bias
h = LayerNorm(x)
x = x + fc2(GELU_tanh(fc1(h) + bias)) + bias
```

Attention segments separate media/frame grids. The merger normalizes, groups 2×2 patches into
width 4608, and computes `fc2(GELU_exact(fc1(merged) + bias)) + bias`, producing Text-width columns.
Those columns replace matching placeholder embeddings. Vision has no autoregressive state.

Frontend admission uses aggregate media bytes, pixels, patch/token budgets and Engine context
capacity. The aggregate limit is 131,072 raw patches / 32,768 merged tokens; a single tower item
uses at most 16,384 merged tokens, additionally bounded by context. Program executes items
sequentially and reuses their output handoff after scattering the previous item.

The prepared prompt stores axis-major `[3,T]` positions in temporal, height, width order:

- Text tokens advance all three axes together.
- Media placeholders use their merged grid coordinates; following text resumes after the maximum
  multimodal coordinate.
- Video timestamps are rendered into prompt text. Position construction uses the prepared media
  grids and token runs.
- `rope_delta = next_multimodal_position - token_count` supplies the offset for subsequent decode.

For the official Text geometry, 64 of each 256-dimensional Q/K head rotate, using 32 frequency
pairs assigned to interleaved sections `[11,11,10]`. Text-only positions reduce to ordinary partial
RoPE because the three axes are equal.

## Vocabulary and frontend resources

Keep three row domains distinct: config `vocab_size` is the embedding/output matrix extent; the
tokenizer defines addressable token IDs; an optional proposal map defines its own shortlist rows.
The official tokenizer has 248,077 addressable IDs within 248,320 matrix rows. Remaining matrix
rows are not assumed zero and do not become public tokens.

Token spelling, special-token roles and EOS are derived from loaded resources. The frontend checks
the tokenizer's supported BPE/normalization semantics and token-domain agreement. The chat
template runs in NInfer's Jinja engine (`third_party/llama-jinja`), compiled once when the model
loads. Mode sampling presets are architecture-owned, with explicit application/request overrides.
Resource loading does not infer execution identity from tokenizer filenames, release names or
sampling values.

### Request preparation

Preparation renders the chat template over the request's messages and tokenizes the result. An
agent client sends its whole conversation again with every request, and every family's frontend
reuses the work of earlier requests:

- The tokenizer keeps the tokens of each run of 64 bytes or more between added tokens, up to
  64 MiB, and drops the least recently used first. A run with the same bytes as a kept one takes
  its tokens without encoding, unless a requested boundary falls inside it or its tokens would
  reach the request's token limit. A byte-level run that starts with the text of one of the 8 most
  recently used kept runs of 4,096 normalized bytes or more takes that run's words up to a word end
  that both texts decide alike, and encodes only the rest.
- The template renders the conversation three times: the prompt, the history without the
  generation prompt (where that prompt starts) and, when an assistant message follows the query,
  the history before a new user turn (whether a next turn keeps it). The two probes run on their
  own threads beside the prompt's render, under the request's deadline. A probe that cannot get a
  thread renders after the prompt.
- A template loop that scans the rest of the conversation from each message (Gemma 4's template
  has two) costs time quadratic in the message count. The Jinja engine builds a loop's per-item
  scope only for a filter test, and its loop object only when the body names `loop`.

#### Tokenization

The process keeps the two most recently inserted vocabularies. A load reuses the parsed
tables only if every byte of `tokenizer.json`, `tokenizer_config.json` and
`generation_config.json` matches. Concurrent loads of an entry wait for one build.
Eviction leaves loaded models with their tables. Each load owns its own prompt runs, so
the vocabulary cache retains no request text.

On a miss the shared loader reserves the token-to-ID index and reads the BPE vocabulary once.
It checks for duplicate IDs with a temporary table of pointers to JSON keys.
It then copies the spellings in ID order and records occupied IDs in a bitmap.
Added tokens can fill gaps without becoming ordinary BPE entries.

On an Apple M2 Max with Apple Clang 21 (`-O3`), median construction on a cache miss took
465 ms for Gemma 4 26B-A4B IT, 297 ms for Qwen3.5-4B and 277 ms for Qwen4-35B-A3B.
Each measurement used nine timed loads after one warm-up, including JSON parsing and
excluding file reads. The fixtures used an empty added-token decoder and EOS ID 1.

The frontend skips to the next possible added token when all markers start with the same byte.
It checks the second byte before comparing candidates and keeps their match order and literal
span exclusions. A one-byte marker can precede any byte.

Byte-level BPE first looks up a whole word by its normalized bytes if the model sets
`ignore_merges`. For words up to 16 bytes, a 128 KiB table supplies the initial ASCII pair
ranks and results. Other pairs use the general merge table. Both tables supply candidates.
The lowest rank wins, with ties going to the leftmost pair. Cached word boundaries store token
counts relative to their run, so a different preceding message can reuse them directly.

Gemma 4's SentencePiece encoder maps a space to U+2581 and looks up code points in pages of
256 entries. A missing symbol falls back to the original bytes. At load time an 8 KiB bitmap
records the last byte of each merge's left operand paired with the first byte of its right
operand, using vocabulary spellings. Until a merge crosses a boundary, neither edge byte can
change. An absent pair therefore proves that the two sides can merge independently. The encoder
keeps all fallback bytes of a code point together and uses the edges of `<0xXX>` at its sides.
These internal cuts never change the request's byte frontiers.

Both encoders merge up to 16 initial symbols on the stack, updating only the adjacent pairs.
Longer pieces use a ranked heap. For runs or uncached byte-level suffixes of at least 4,096
bytes, each call can reuse pieces up to 16 bytes long within that run. Its 4,096 slots borrow
the input bytes and hold up to four IDs and their relative byte ends each (128 KiB on a
64-bit host). Hits require equal lengths and bytes. Repeating the most recent long run skips
hashing when a direct comparison succeeds.

The table gives median CPU milliseconds per new input on an Apple M2 Max with Apple Clang 21
(`-O3`). It covers the user text from the 8K and 64K independent TTFT fixtures, the 32-tool
JSON fixture and 93,649 bytes of C++ source. A distinct numeric prefix prevents whole-run
reuse. Each case has 16 calls for larger inputs or 32 below 40,000 bytes, after two warm-ups.
The timings exclude tokenizer construction, template rendering and inference.

| Tokenizer | 8K prose | 64K prose | Tool JSON | C++ |
|---|---:|---:|---:|---:|
| Gemma 4 26B-A4B IT | 0.494 | 4.296 | 0.232 | 1.608 |
| Qwen3.5-4B | 0.470 | 3.331 | 0.301 | 1.449 |
| Qwen4-35B-A3B | 0.252 | 2.305 | 0.312 | 1.040 |

## State and numerical boundaries

Each StateImage contains the Text GDN state and continuation hidden. Per GDN layer, recurrent
state has one `[Dv,Dk]` matrix per value head, and convolution history has
`(2 * key_width + value_width) * (kernel_width - 1)` values. Program sizes Device/Host StateImage
capacity under the [context resource contract](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html#configuration-and-bounds).
ReplaySSM records are separate pending-round scratch when speculation is enabled.

Text GQA KV grows with visible context. Selected MTP owns separate KV; DFlash backends own the
state described in their reference. Continuation hidden values and prefix checkpoints belong to
Program. Workspace, storage capacities and graph buffers are derived from actual parameters and
startup options by the planners described in [Engine architecture](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html).

Speculation verifies the candidate sequence against processed target distributions, commits the
accepted prefix and continuation state, then publishes output. Greedy acceptance compares a
proposal token with the target argmax for that verify column. Sampling uses the defined proposal
acceptance and correction distribution. This does not impose token or logits equality between
different quantization, prefill or kernel paths.

### Invariant attention

Attention's split-KV routes choose their key splits from the call's window, width and batch, so
the FP32 reduction of a column's keys, and its rounded output, depend on the calls it shares.
`--invariant-attention` fixes that for the text attention: every call of 1 to 16 columns per
sequence (64 for one sequence verifying a lookup window longer than 15), at any batch size, takes
the small-T routes, each split covers the keys `[s * N, (s + 1) * N)`, and each storage runs one
key tile and one reduction order. `N` is the fewest keys, a multiple of the 64-key page, that keep
the engine's whole context within 85 splits (`causal_attention_invariant_segment_keys`), so every
call of one engine uses the same segments. A column's attention output is then the same bytes at
any decode width, verification window and batch. The other Ops keep their width-dependent routes,
so logits can still differ between widths; MTP attention keeps its tuned splits. Workspace
reserves for either schedule. The op tests (`--invariant-only`) compare widths 1, 3 and 8 and a
batch of two byte for byte over every storage.

Each floating-point Op is qualified against its independent mathematical oracle over represented
public inputs. Packed weights are decoded with their stored scales. Exact transforms use exact
oracles; private accumulation, staging and reduction order use the Op's numerical criteria.
[Op development](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html) owns that qualification contract.
