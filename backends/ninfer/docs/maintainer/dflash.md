# DFlash and DFlash2

DFlash backends propose several tokens with one masked-block forward, conditioned on committed
target hidden features. The target verifies the proposal causally and remains the output authority.
NInfer implements DFlash and DFlash2 as optional components of the
[Qwen3.5 model](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html), and DFlash2 as one of
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen4-exp-model.html) ([below](#qwen38-flash-next)) and of
[Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html) ([below](#inkling-2)). Their private config and
bindings select the stored weights; startup chooses one backend, draft width and proposal head.

This reference owns model mathematics, proposal distributions and backend state. Scheduling,
publication and common transactions are defined by [Engine architecture](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html).

## Configuration and current geometries

Both draft configs use `model_type=qwen3` and identify `DFlashDraftModel` or `DFlash2DraftModel`.
They supply draft layer count, attention/FFN dimensions, norm epsilon, one-dimensional RoPE theta,
layer attention types, sliding window, target block IDs and mask token ID. DFlash2 also supplies
convolution tap/group dimensions and selector rank/top-k. The hidden width and embedding/output
semantics come from the target. Exact fields are parsed in
[`config.cpp`](../../src/models/qwen3_5/config.cpp).

| Quantity | Official 35B-A3B DFlash | Official 27B DFlash2 | incoai 35B-A3B DFlash2 |
|---|---:|---:|---:|
| Hidden width H | 2048 | 5120 | 2048 |
| Draft layers | 6 | 5 | 6 |
| Intermediate width | 6144 | 17408 | 6144 |
| Q heads / KV heads / head dimension | 32 / 8 / 128 | 32 / 8 / 128 | 32 / 8 / 128 |
| Target block IDs | `[1,6,11,16,22,27,32,37]` | `[5,19,33,47,61]` | `[1,6,11,16,22,27,32,37]` |
| Attention pattern | Five local layers, then one full layer | Five local layers | Six local layers |
| Sliding-window scalar S | 4096 | 2048 | 2048 |
| Norm epsilon / RoPE theta | `1e-6` / `1e7` | `1e-6` / `1e7` | `1e-6` / `1e7` |
| Dynamic convolution | — | Two taps, group width 16 | Two taps, group width 16 |
| Candidate selector | Per-position argmax | Top-16 conditional path, rank 256 | Top-16 conditional path, rank 256 |

The current Engine accepts startup draft count K in `1..15` and concurrency B in `1..8`. The
physical block width is `W=K+1`, containing one anchor and K masks. K is a runtime choice, not a
weight dimension; the artifact does not carry a drafter's training block, so a count past it (seven
for [incoai's 35B-A3B drafter](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2), trained on
blocks of eight) runs and drafts positions the drafter never saw.

DFlash2 has two execution routes with the same mathematics. The fused Ops (the context materializer
of five local layers, the fused convolution prepare and finish) implement the official 27B geometry:
H 5120, intermediate width 17408, five local layers. Any other DFlash2 geometry
(`DraftConfig::fused_dflash2` is false) runs the composed route: the context through the per-layer
projections, norms, RoPE and ring appends that DFlash uses, and each convolution branch as
`rmsnorm`, the kernel projection into FP32 coefficients and `ops::dynamic_grouped_conv`, whose
contract takes any H that is a multiple of the group width. The two routes place their BF16
roundings differently: the composed route stores the normalized input and each branch's projected
output as BF16 tensors and keeps every coefficient in FP32, while the fused Ops keep those two
private and round the finish delta to BF16. Neither is the other's bit pattern; the target verifies
every draft either way.

## Target conditioning and context

Let F be the target's processed-token frontier. The target has consumed positions `[0,F)` and
already selected the next token `a=x_F`, which is the unprocessed anchor. Before proposing, the
backend materializes any committed pending target features so its context also reaches F.

For each processed position t, let `r_t^l` be the complete residual output of zero-based target
block l, after both mixer and FFN residual additions. Conditioning is:

```text
s_t = concat(r_t^l for l in target_layer_ids, in recorded order)
c_t = plain_rmsnorm(W_feature s_t, context_norm)
plain_rmsnorm(x,w) = w * x / sqrt(mean(x^2) + eps)
```

The feature projection is bias-free. A hidden-state API that counts the embedding as boundary zero
would expose block l at boundary l+1; the stored IDs are block IDs. Features are captured before
the next block's input norm or final Text norm. Multimodal inputs use the same target residual
capture after Vision embedding replacement.

Each draft layer independently projects this common c_t into its context K/V:

```text
k_raw^l(t) = W_context_key^l c_t
k_ctx^l(t) = rope_1d(plain_head_rmsnorm(k_raw^l(t), key_norm^l), position=t)
v_ctx^l(t) = W_context_value^l c_t
```

Context prefill performs feature projection and these K/V projections. It does not run prompt
tokens through the draft residual/MLP stack. Context uses absolute scalar Text cache positions and
full-head split-half RoPE; it does not use the target's partial three-axis MRoPE.

Source K/V parameters are used for both query-block and context projections. Their logical roles
and Uses remain separate; the official recipes share compatible physical data. The representation
of one role can be selected independently of the other.

DFlash2's fused context materializer stores BF16 K and BF16 V (this fork's BF16 profile is
symmetric; V is not converted to FP16). Raw K has no
observable BF16 cast between projection and head normalization. This complete contract is in
[`context_kv_materialize.h`](../../include/ninfer/ops/context_kv_materialize.h). If a prefill chunk
exceeds the local ring capacity, only its final live window needs storage; the context frontier
still advances by the complete chunk.

## Query block and attention masks

The draft input is the target embedding of:

```text
absolute position   F       F+1       F+2       ...       F+K
input token         a       MASK      MASK                MASK
role                anchor  proposal  proposal            proposal
```

The anchor conditions the block but is not sampled from its draft output. Mask output i predicts
the token at the same absolute position, without the target causal LM's next-token shift. All
proposals come from this one forward.

Draft attention is non-causal over context and query-block K/V. For a local layer with scalar S:

```text
allowed(p_query, p_key) = abs(p_key - p_query) < S
```

Endpoints at distance S−1 are included; distance S is excluded. Populated sequence bounds clip
the symmetric interval. With a full left context and `p_query=F+i`, the row sees at most `S-1-i`
context positions, plus all W query rows for the supported widths. A full layer attends all
populated context and query rows. These masks are specified by
[`sliding_window_attention.h`](../../include/ninfer/ops/sliding_window_attention.h) and
[`softmax_attention.h`](../../include/ninfer/ops/softmax_attention.h).

## DFlash backbone and proposal

Each layer uses plain RMSNorm, full-head Q/K normalization and scalar RoPE:

```text
n = plain_rmsnorm(x, input_norm)
q = rope_1d(plain_head_rmsnorm(W_query n, query_norm), positions)
k = rope_1d(plain_head_rmsnorm(W_key n, key_norm), positions)
v = W_value n
a = attention(q, concat(K_ctx,k), concat(V_ctx,v), scale=1/sqrt(D), layer_mask)
y = x + W_output a
m = plain_rmsnorm(y, post_attention_norm)
x_next = y + W_down(SiLU(W_gate m) * (W_up m))
```

After final plain RMSNorm, the mask columns go through the selected proposal head. DFlash uses
per-column argmax, either over public vocabulary rows of the full Text head or over the indexed
proposal head followed by token-ID remapping. Thus its actual proposal q is a point mass, including
when target sampling uses positive temperature.

Changing W can change every proposal because attention is non-causal. A shorter block is not
required to match the prefix of a longer block.

## DFlash2 dynamic convolution

DFlash2 adds a dynamic grouped convolution around both attention and MLP. Each branch has input
and output sides, two taps and a group width of 16. For normalized branch input X, with
`X[b,i,g,j]`, `g=0..H/16-1`, `j=0..15`:

```text
delta = reshape(W_delta X, [B,W,2 sides,2 taps,H/16 groups])

Conv_s(X)[b,i,g,j]
  = (base[s,0,g,j] + delta[b,i,s,0,g]) * X[b,i,g,j]
  + 1{i>=1} * (base[s,1,g,j] + delta[b,i,s,1,g]) * X[b,i-1,g,j]
```

Base coefficients vary by channel; dynamic increments are shared by the 16 channels in a group.
Position zero has no preceding tap. The convolution has no history across requests or rounds.
The output side reuses the delta computed from that branch's normalized input, applying it to the
branch output rather than projecting delta again.

Each DFlash2 layer performs:

```text
n = plain_rmsnorm(x, input_norm)
(prepared_a, finish_delta_a) = attention_conv.prepare(n)
q, k, v = query_key_value(prepared_a)
q, k = plain_head_rmsnorm_and_rope(q, k, positions)
a = noncausal_attention(q, concat(K_ctx,k), concat(V_ctx,v), layer_mask)
y = x + attention_conv.finish(W_output a, finish_delta_a)

m = plain_rmsnorm(y, post_attention_norm)
(prepared_m, finish_delta_m) = mlp_conv.prepare(m)
z = W_down(SiLU(W_gate prepared_m) * (W_up prepared_m))
x_next = y + mlp_conv.finish(z, finish_delta_m)
```

The native fused prepare emits BF16 prepared input and BF16 finish delta. Internal normalized
input and projected coefficients are private intermediates; finish consumes the represented delta
from prepare. The contract is
[`dynamic_grouped_conv.h`](../../include/ninfer/ops/dynamic_grouped_conv.h). After all layers, final
plain RMSNorm produces mask hidden columns for the selector.

## DFlash2 candidate path

For each mask hidden h_i, the selected head produces stable top-16 unary scores u_i and global
token IDs C_i. An indexed proposal head remaps shortlist rows before codebook access. Unary top-16
selection does not apply target penalties, temperature or top-k/top-p/min-p.

Let predecessor/successor codebooks have shape `[vocab_size,R]` and the hidden projection have
shape `[R,H]`. The current selector receives its projected hidden g_i as BF16, candidate scores as
FP32 and codebooks as BF16. The codebooks stay in mapped host memory (`Residency::Mapped`): the
selector reads only the rows of a round's candidates, over the bus. For predecessor candidate p
and current candidate c:

```text
g_i = W_hidden h_i
pred_token(i,p) = anchor          if i=0
                  C_(i-1)[p]     otherwise
E_i[p,c] = u_i[c] + sum_r W_pred[pred_token(i,p),r] * g_i[r] * W_succ[C_i[c],r]
```

The path is a left-to-right conditional walk using the actual selected predecessor:

```text
temperature <= 0:
    j_i = lowest-rank argmax_c E_i[j_(i-1),c]
    q_i = one_hot(j_i)

temperature > 0:
    q_i[c] = softmax_c(E_i[j_(i-1),c] / temperature)
    j_i ~ q_i

d_(i+1) = C_i[j_i]
```

For i=0 every predecessor row refers to the anchor. This is a conditional walk, not global path
optimization. The Op retains the actual FP32 q_i and global candidate IDs for target correction.
It ignores other target sampling controls. The RNG key uses request seed, `F+i` and the distinct
DFlash2-proposal purpose; compact-batch row does not define random identity. Exact inputs,
tie-breaking and storage are in
[`candidate_selector.h`](../../include/ninfer/ops/candidate_selector.h).

## Target verification and committed prefix

For each request, let P be the number of proposals that can be verified this round, `0<=P<=K`,
and Q=P+1 the target's live input width. The physical allocation still has W columns:

```text
verify input       a       d_1     d_2       ...       d_P
input position     F       F+1     F+2                 F+P
target output      p_0     p_1     p_2                 p_P
predicts position  F+1     F+2     F+3                 F+P+1
```

Proposal d_(i+1) is checked against target p_i. Target distributions include the public vocabulary
mask and configured penalties/temperature/filters, with accepted proposal history added as the
scan advances. Greedy verification accepts the matching target-argmax prefix. At the first
mismatch it emits the target correction; all-accept emits the bonus from p_P.

For positive-temperature target sampling, DFlash2 uses its retained conditional proposal
distribution q:

```text
accept d_(i+1) with probability min(1, p_i[d_(i+1)] / q_i[d_(i+1)])
on rejection: r_i(v) = max(p_i(v) - q_i(v), 0)
              correction ~ r_i / sum_v r_i(v)
on all accept: bonus ~ p_P
```

DFlash's drafts are greedy and go through coupled verification
(`speculative_accept_coupled_drafts`, shared with MTP): column i draws t_i from p_i with the decode
key of position F+i+1, keeps d_(i+1) while it equals t_i, and commits t_i at the first difference
or after the last draft, so a greedy draft survives with probability p_i[d_(i+1)]. Both preserve
the processed target distribution for the verify path. Different draft formats, shortlist heads or
block widths can change acceptance and throughput; their logits need not match one another.

### Live widths

The two backend implementations use different proposal extents near a request tail:

| Extent | DFlash | DFlash2 |
|---|---|---|
| Proposal attention/masked input | Q=P+1 live columns | All W=K+1 columns |
| Target attention and GDN | Q=P+1 live columns | Q=P+1 live columns |
| Candidate prefix checked | First P proposals | First P proposals with their actual q |

DFlash2 computes its configured W-column proposal even when only a prefix can be verified. Its
proposal-valid tensor and target-valid tensor have different meanings. Columns outside the
target live extent have no logical state effect. P=0 verifies only the anchor and selects a target
output.

### Publication and state alignment

If A proposals are accepted, target verification licenses
`y=[d_1,...,d_A,correction_or_bonus]`, with L=A+1 outputs. Frontend preview chooses the final prefix
length N, `0<=N<=L`, accounting for EOS, stop, budget and cancellation.

When N>0, the transaction commits N target input rows `[a,d_1,...,d_(N-1)]` and publishes N output
tokens `[y_1,...,y_N]`. Continuation hidden comes from verify column N−1, and y_N becomes the next
unprocessed anchor. Target KV, GDN Fold, generated-token counters and frontier advance together.
The Fold uses records from this physical verify block, not a separately recomputed numerical path.

The first N columns of captured target features become pending context work. Context may remain at
F while target state advances to F+N. Before the next proposal, or before retaining a checkpoint,
fork or Host replica, those features are materialized and context catches up. N=0 cancellation
commits no new state and releases the sequence; it does not undo earlier adopted commits.

## Backend storage and lifecycle

Local draft layers store K/V in cyclic rings; full draft layers use paged KV. A full pool exists
only when selected draft config has full-attention layers. The official DFlash2 instance therefore
has five local rings and no full draft pool. Its ring payload per state image is:

```text
5 layers * (2-byte K + 2-byte V) * 8 heads * 128 * 2048 = 40 MiB
```

For frontier F_ctx and ring capacity S, the live interval is `[max(0,F_ctx-S),F_ctx)`, and absolute
position p uses physical slot `p mod S`. Frontier and coverage are sequence metadata. Old bytes
outside the live interval are unreachable.

Query-block K/V, candidate paths, q, verify results and GDN records are round scratch. Pending
features survive commit until context catch-up, but are not checkpoint payload. Increasing K
expands these transient extents; it does not increase DFlash2's 40 MiB ring image or introduce
cross-round convolution history.

Device fork, turn checkpoints, Host replicas and restore carry the backend context together with
target state and continuation metadata. Their coverage must agree. These rules are shared with
[context scheduling](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html) and
[ReplaySSM](https://iamwavecut.github.io/ninfer-all/docs/maintainer/replayssm-gdn.html).

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next carries its DFlash2 drafter as an optional `dflash2` component beside the text
model, which `--spec dflash2` loads and drafts with. The drafter shares the mathematics above with
this geometry:

| Quantity | Flash-Next DFlash2 |
|---|---:|
| Hidden width H | 2560 (the target's) |
| Draft layers | 5, all local |
| Intermediate width | 7680 |
| Q heads / KV heads / head dimension | 32 / 8 / 128 |
| Target block IDs | `[5,15,25,35,45]` |
| Sliding-window scalar S | 2048 |
| Norm epsilon / RoPE theta | `1e-6` / `1e4` |
| Dynamic convolution | Two taps, group width 16 |
| Candidate selector | Top-16 conditional path, rank 256 |

The target's residual is a hyper-connection stack of four FP32 streams. The feature of block l at
position t is what the drafter's config names (`target_feature`), once block l's MoE output is
written into the streams:

- `stream_mean`, the default: the streams' mean, rounded to BF16
  (`hyper_connection_stream_mean`).
- `attention_read`: block l+1's attention read of the streams, the BF16 input of its attention that
  `hyper_connection_read` computes with block l+1's attention mixer (the final mixer's after the
  last block). The PLE that block l+1 may add first is not in it.

The five blocks' features are concatenated in recorded order. incoai's drafter reads the mean:
with Coder IQ1_M, host experts and seven drafts on an RTX 3090 it kept 3.62 tokens a round on code
and 2.27 on prose with the mean, 2.50 and 1.81 with the read.
[RadixArk's Qwen4-35B-A3B drafter](#qwen4-35b-a3b) reads the read. The published drafter, nazeshinjite's Q4_0 GGUF of incoai's release, keeps every matrix in its stored
Q4_0 blocks, which Linear runs as stored; its norms and convolution bases are BF16 (the GGUF's F32
words are BF16 values) and its codebooks are Q4_0 rows the selector gathers
([`candidate_selector.h`](../../include/ninfer/ops/candidate_selector.h)). The selector reads no
other block type: beside the matrices of nazeshinjite's Q8_0 GGUF, `--codebooks-gguf` takes the
codebooks from the Q4_0 GGUF ([measured](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#convert)). Each layer's context
K/V projections bind the layer's own K/V objects. `scripts/pods/attach_dflash2.py` appends the
component to a converted artifact without changing its other bytes. The config accepts one to eight
local layers over a window of 2048 or 4096 with the heads, convolution and selector listed.

The executor ([`executor.cpp`](../../src/models/qwen4_exp/executor.cpp)) owns the features, the
rings and every input word; [`dflash2.cpp`](../../src/models/qwen4_exp/dflash2.cpp) holds the
operands and the two calls:

- A pass captures each tapped block's features for the columns it may commit: a prompt chunk's last
  S positions, a decode step's and a verification's columns. A commit materializes the kept
  columns' context K/V into the sequence's ring lane at once, so no features stay pending across a
  round; a span of several prompts materializes each sequence's last S positions after the span.
- Each draft layer has one ring of every sequence's lane: 5 layers * (2-byte K + 2-byte V) * 8 heads
  * 128 * 2048 = 40 MiB a sequence. Snapshots and context images carry the lane beside the target
  state; a restored sequence drafts again only with its lane.
- A round's proposal runs the masked block of K + 1 columns at positions F..F+K for every drafting
  sequence at once (K at most 7: incoai's drafter predicts blocks of 8 positions, its config's
  `block_size`, and a wider round verifies more than eight columns on a slower route; ten drafts on
  two RTX 3090s decoded at 74 tok/s against 177 with seven), the target's head over the K mask
  columns, the logits' top 16 (`candidate_topk`) and the selector's greedy walk. The acceptance is
  the coupled one MTP uses, so every committed token is the target's own draw at any temperature,
  and q is not read. `--draft-min-p P` verifies through the first draft whose selector confidence
  (its candidate's weight in the softmax of its 16 edges at temperature 1) is at or below P.
- A single sequence's proposal replays the CUDA Graph of its block width, and a commit's context
  call the graph of its run length; the warm-up captures both, so a request takes no device memory
  for them. A round of several sequences runs both calls eagerly.
- With tensor parallelism the first GPU runs the masked blocks and selector. Each GPU projects
  the mask columns through its own rows of the shared vocabulary head and selects its 16 highest
  scores. Each additional GPU returns 128 bytes per column. The first GPU merges these candidates
  in descending score order, breaking ties by global token ID. A separate proposal head runs
  on the first GPU. Pipeline stages are unsupported.

## Qwen4-35B-A3B

[Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html) takes [RadixArk's drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
an SGLang release of BF16 safetensors, through the Flash-Next executor and drafter above with this
geometry:

| Quantity | Qwen4-35B-A3B DFlash2 |
|---|---:|
| Hidden width H | 2048 (the target's) |
| Draft layers | 5, all local, causal inside the block |
| Intermediate width | 6144 |
| Q heads / KV heads / head dimension | 16 / 2 / 128 |
| Target block IDs | `[19,23,27,31,35]` |
| Sliding-window scalar S | 2048 |
| Norm epsilon / RoPE theta | `1e-6` / `1e7` |
| Dynamic convolution | Two taps, group width 16 |
| Candidate selector | Top-16 conditional path, rank 256 |

- The config's `is_causal` makes each block row attend to the ring and to the block rows at or
  before it (`SlidingWindowMask::Causal`); the converter writes it as the drafter config's
  `causal`. A causal drafter has local layers only.
- Its feature is `attention_read`. The release does not say which reduction of the four streams
  its training used, and SGLang (c19e9c7d) wires no taps for this architecture. Over
  UD-IQ4_XS with seven drafts on an RTX 3090, greedy, a round kept these tokens on code without
  thinking and on AIME 2026 problem 1 with thinking:

  | Feature at the five taps | Code | AIME |
  |---|---:|---:|
  | Mean of the streams | 2.47 | 4.26 |
  | One stream (each of the four) | 1.38-1.72 | 1.46-2.86 |
  | Block l+1's attention read | 3.95 | 5.89 |
  | The final mixer's read | 2.57 | 4.85 |
  | Mean at blocks l-1, l+1 | 2.29, 2.54 | 3.65, 4.35 |
  | Block l's own attention read | 1.91 | 3.06 |

- `scripts/pods/attach_dflash2.py --safetensors` keeps every tensor's BF16 words, or with
  `--matrix-format q8_0` or `q4_0` stores the projections as Q8_0 or Q4_0 blocks (ggml's reference
  rounding; `tests/convert/test_gguf_blocks.py` holds Q4_0 to a transcription of ggml's); the
  selector's codebooks stay BF16 rows, which the selector reads as stored. It writes
  `target_feature` `attention_read` for an SGLang release unless `--target-feature` names another.

## Inkling 2

Inkling 2 carries incoai's [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
as an optional `dflash2` component beside the text model (`--source dflash2=DIR --components
...,dflash2`), which `--spec dflash2` loads and drafts with:

| Quantity | Inkling 2 DFlash2 |
|---|---:|
| Hidden width H | 2304 (the target's) |
| Draft layers | 5, all local |
| Intermediate width | 6912 |
| Q heads / KV heads / head dimension | 32 / 8 / 128 |
| Target block IDs | `[5,23,41,48]` |
| Trained block | 8 (the anchor and 7 masks) |
| Sliding-window scalar S | 2048 |
| Norm epsilon / RoPE theta | `1e-6` / `1e4` |
| Dynamic convolution | Two taps, group width 16 |
| Candidate selector | Top-16 conditional path, rank 256, edges soft-capped at 30 after the correction |

The ids count the 48 visits of the looped stack: id v below 48 is visit v's input (visit v - 1's
output), and 48 is the final norm's rows, the capture the release's SGLang patch and the DSpark
drafter share. The anchor and the mask token (200056) take the target's normed token rows, and the
target's head scores the mask columns over its 201,024 stored rows without its soft cap; the
selector's unary scores are those logits, its edges take the release's `final_logit_softcapping`
of 30 after the correction (`selector_softcap_mode` `after_correction`). The converter keeps the
release's BF16 convolution and selector projections, norms, bases and codebooks and stores the
other projections as Q8_G32 rows, as the Qwen3.5 recipe does.

[`models/dflash2`](../../src/models/dflash2/drafter.h) composes the drafter from the runtime-shape
Ops, and [`dspine::Runtime`](../../src/models/dspine/runtime.h) runs it as it runs a DSpine
drafter ([DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html#state)): a ring lane of 2048 positions per sequence (5
layers * (2-byte K + 2-byte V) * 8 heads * 128 * 2048 = 40 MiB), the taps of every pass, commits,
snapshots and context-cache images. In the Engine it is a block drafter as DSpark is: a round drafts
for one decoding request, up to 7 drafts, with the adaptive width (`--adaptive-mtp`), the timing
gate and `--draft-min-p` over the selector's confidence. The target keeps a draft only while it
equals its own keyed draw, so the output is plain decoding's at any temperature; q is not read.
The window bounds what the drafter sees: an answer that copies text from more than 2048 positions
back is drafted from the last 2048 only ([measurements](https://iamwavecut.github.io/ninfer-all/docs/inkling-results.html#measurements)).

## Gemma 4

Gemma 4 31B carries z-lab-layout DFlash drafters as optional components beside the text model:
`dflash` (a drafter without a Markov head, such as manateelazycat's
[Gemma-4-31B-IT-Heretic-Draft-DFlash](https://huggingface.co/manateelazycat/Gemma-4-31B-IT-Heretic-Draft-DFlash))
and `dspark` (the same backbone with a vanilla Markov head of rank 256, such as Hikari07jp's
[DSpark-Gemma-4-31B-draft](https://huggingface.co/Hikari07jp/DSpark-Gemma-4-31B-draft)). The
converter takes each from its `DFlashDraftModel` directory (`--source dflash=DIR`,
`--source dspark=DIR`, `--components text,dflash,dspark`), and `--spec dflash` or `--spec dspark`
loads one of them.

| Quantity | Gemma 4 31B DFlash and DSpark |
|---|---:|
| Hidden width H | 5376 (the target's) |
| Draft layers | 5: four sliding-window layers, then one full-attention layer |
| Intermediate width | 10752 |
| Q heads / KV heads / head dimension | 64 / 8 / 128 |
| Target layer ids | `[1,12,23,35,46,57]` of 60 tap positions |
| Trained block | 16 (the anchor and 15 masks); Gemma 4 verifies up to 7 drafts |
| Sliding window | 2048 |
| Norm epsilon / RoPE theta | `1e-6` / `1e6` (NeoX, the full head) |
| Mask token | 4 |
| Head | the target's tied head under its final soft cap of 30 |
| Markov head (`dspark`) | `markov_w1`, `markov_w2`: BF16 [262144, 256] each |

Tap position p is the output of target block p (Hugging Face's `hidden_states[p + 1]`), the
residual after the block's layer scalar, which the executor stores after each tapped block. The
anchor and the mask token take the target's token rows scaled by the square root of H, as the
target's embeddings are. The converter refuses a checkpoint whose width, token rows, tap count,
soft cap or layer types differ from the target's, a Markov head of another rank or type, a
confidence head, and any tensor the drafter does not implement; it keeps the norms and the Markov
tables in BF16 and stores the projections as Q8_G32 rows.

[`models/dflash`](../../src/models/dflash/drafter.h) composes the drafter from the runtime-shape
Ops:

- Context: c = rmsnorm(fc(taps), hidden_norm) per committed position; each layer's own key and
  value matrices project it, its key norm and RoPE at the position follow, and
  `kv_cache_append_prefix` stores the K/V in that layer's ring.
- Block: [anchor, mask x K] at positions L..L+K through Qwen 3 layers (input norm, Q/K norms per
  head, RoPE, attention at scale 1/sqrt(128), SiLU MLP), non-causal inside the block
  (`SlidingWindowMask::Symmetric`), then the final norm and the target's head over the mask
  columns.
- 64 query heads: the attention Op takes 32 query heads over 8 KV heads (group 4). A layer runs it
  twice: call g gathers heads 8 j + 4 g .. 8 j + 4 g + 3 of every KV head j into a 32-head query
  (one `cudaMemcpy2DAsync` of 1 KiB rows at a 2 KiB pitch), and its output returns to the same
  slots before the output projection. Each call's group of four reads the KV head that the
  drafter's group of eight reads, so the result is the 64-head attention.
- Rings: the sliding-window layers read rings of 2048 positions; the full-attention layer reads a
  ring of the smallest capacity of 2048, 4096 or 8192 that holds `--max-context` and a block.
  Past 8192 positions that layer sees the last 8192 only, which changes the drafts but not the
  output. `dspine::Runtime` holds one ring per capacity. A lane of one sequence at
  `--max-context` 4096: 4 layers * 2048 + 1 layer * 8192 positions * 8 heads * 128 * 4 bytes =
  64 MiB.
- Candidates: the 16 best rows of the head's logits without the soft cap (`candidate_topk`), then
  the soft cap on their scores (monotone, so the 16 rows stay the best). A `dflash` drafter drafts
  each row's first candidate, its confidence the candidate's softmax weight over the 16 capped
  scores. A `dspark` drafter adds the Markov bias W2[c] . W1[previous] to each capped score and
  chains greedily from the anchor: that is `candidate_selector_path` with W1 as the predecessor
  codebook, W2 as the successor codebook, a projected hidden state of ones and no edge soft cap.
  The truncation to 16 candidates changes only the drafts.

In the Engine both are masked block drafters, as a DSpine drafter is: up to 7 drafts a round,
`--lookup-ngram` beside them, and the coupled verification, so every committed token is the
target's own draw at any temperature and the output equals plain decoding's.

## Execution flow

```mermaid
flowchart TD
    A["Committed target state + unprocessed anchor"] --> B["Materialize pending target features"]
    B --> C["One masked draft block"]
    C --> D["Proposal head; DFlash2 conditional selector"]
    D --> E["Causal target verify; retain GDN records and target features"]
    E --> F["Target acceptance and correction"]
    F --> G["Frontend preview chooses N outputs"]
    G --> H["Commit N input rows, continuation and pending features"]
    H --> I["Publish N outputs"]
    I --> B
```

The finite model implementation is in
[`execution/draft.cpp`](../../src/models/qwen3_5/execution/draft.cpp); storage is in
[`program/storage/draft_context.cpp`](../../src/models/qwen3_5/program/storage/draft_context.cpp).
Workspace planners and CUDA Graph profiles use the selected parameters and startup widths. Native
Ops retain their own format, shape, numerical and state-transition contracts.
