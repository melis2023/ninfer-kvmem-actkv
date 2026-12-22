# Flash-Next drafting

Configure MTP or DFlash2 for a specific batch size.

[Return to Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html)

## MTP speculative decoding

`--spec mtp --draft-tokens N` (1 to 15) decodes with the MTP block of an artifact converted with it
([Convert](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#convert)); without the block the engine refuses to start. Without `--spec`, an artifact
with the block and host experts drafts up to three tokens a round with `--draft-min-p 0.5` (a
verification window's routes share the layer's missing experts, which the CPU computes while the
cached ones run; a round of several requests verifies at most 64 tokens,
[below](#mtp-with-several-requests)), unless it also carries the DFlash2 drafter, which then drafts
on one device ([DFlash2](#dflash2-speculative-decoding); a Qwen4-35B-A3B artifact keeps its MTP
block); with disk experts it decodes without
drafts ([below](#mtp-with-several-requests)), and `--spec none` decodes without drafts. An
[Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#drafting) artifact also drafts with device experts when the engine serves one
request at a time, and a [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#running) artifact drafts up to six tokens a
round with host experts and, on one device, with device experts. Decoding
requests then run rounds: the MTP block (one more sparse-attention layer with its own 512-expert
MoE, its own final mixer and the model's head, or the artifact's proposal head) drafts N tokens
from the stack the model left at the request's last position (the head's argmax at each step; with `--gumbel-sampling` a sampled
request's draw under the target's keyed noise, [coupled draws](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)), the
model verifies the last sampled token
and the N drafts in one pass, and the acceptance keeps the drafts while they equal the model's own
draw at each position, then commits the model's draw at the first difference (or after the last
draft). The acceptance samples as the request does (greedy, temperature and top-k/top-p/min-p,
presence and frequency penalties counting the drafts kept before each position, the grammar's masks,
logprobs from each position's own distribution), drawing each position with the request's seed and
that position as the key, the key plain decoding uses there. Every committed token is thus the
model's own draw whatever was drafted. Verification width and batch composition can still change
floating-point reductions, so neither greedy nor sampled answers are promised to match plain decode
byte for byte. The kernels are qualified against independent mathematical oracles; exact repetition
holds the execution configuration fixed. Acceptance is bounded by the remaining output and
thinking-token budgets, including the correction or bonus token.

`--draft-min-p P` optionally ends a round's drafting at the first draft whose absolute
probability over the public vocabulary is at or below P. The round verifies the drafts up to and
including that one, so every round verifies at least one; P=0 disables the calculation and P=1
drafts and verifies one. A batch drafts until each of its requests has reached such a draft (or the
last step) and verifies each request's own selected prefix, the rows packed at their own widths
(all at the largest one when a request gathers logprobs). This is distinct from the sampling
`--min-p` filter. With a floor, a single request whose MTP draft follows a verification on one GPU with
device-resident experts uses CUDA Graph conditionals. After each draft, the GPU reads the
confidences computed so far and launches the next step only if every confidence exceeds the floor.
The first draft at or below the floor participates in verification. Eager chains with a floor read
the confidence on the host between steps. Verification widths up to 8 have their own CUDA Graphs. A round of several requests runs without
graphs; the graphs of a single request's passes are captured at startup and shared by the
sequences. The floor is part of the disk context-cache profile. `--spec mtp` keeps the full window
unless `--draft-min-p` is set; the automatic drafting uses 0.5 (0.9 for Qwen4-35B-A3B's six
drafts, [MTP with a confidence
floor](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#mtp-with-a-confidence-floor-on-one-gpu)) unless `--draft-min-p` sets another
floor (0 keeps the full window). On an RTX 4090 with the IQ3_S release's
host experts (EPYC 7V13, 32-CPU quota, 64K context; 256 greedy tokens after a code prompt, a prose
prompt and a 31,865-token document, once per `--kv-dtype` format) three drafts with the floor 0.5
decoded 1.040 times as fast as without it (geomean of 27 pairs, 0.953-1.131, slower in 5): a round
drafted 2.48 tokens instead of 3 and committed 2.27 instead of 2.31.

The verification leaves the sequence's state where it was: each Gated DeltaNet layer records its
transitions and the commit replays the kept ones into the state (the Qwen3.5 family's ReplaySSM
fold), the sparse-attention indexer's tail and the PLE convolution history advance over the kept
positions from what the verification recorded, and the n-gram context is hashed again over them. The
MTP block follows every token the model takes in (prompt chunks too), with a KV cache of its own the
size of one sparse-attention layer's (2 KiB a position in BF16), so a request can draft as soon as
its prompt is in, a prefix the context cache restores included. Following a token runs the block's
attention, which leaves its KV and indexer state, and its router, whose routes the expert cache
counts, but not its experts: only a draft reads the stack they leave. Up to eight requests run their
rounds together, one MTP pass for all of them per draft and one verification pass. A request decodes
without drafts when its prompt ends with a media token, near the end of its context, with one token
left in its output or thinking budget, and while a `--post-thinking` request still reasons. N-gram
copy proposals (`--ngram-draft-tokens`) are not available for this model; a nonzero
`--mtp-attention-window` is refused.

An artifact converted with `--proposal` stores a proposal head: 131,072 rows of the output head in
its own blocks, for the tokens that the repository's frequency ranking lists first
([Speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/drafting.html#speculative-decoding)). The MTP block's drafts then project through
those rows instead of the whole head, and a draft's probability for `--draft-min-p` is taken over
them; `--full-draft-head` keeps the whole head and `--lm-head-draft` requires the proposal head.
Rows that are the output head's own GGUF rows are read from the output head (under tensor
parallelism from its whole copy on the first device), and the proposal head's copy stays in the file.
A DFlash2 drafter that `attach_dflash2.py` attached to such an artifact projects its drafts through
the proposal head too, under tensor parallelism only with `--lm-head-draft`. Beside the proposal
head's rows the drafts score the last 512 tokens of the running requests' texts that it does not
list (not under tensor parallelism). [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#drafted-rounds) measures both;
the published Flash-Next and Edge0 artifacts store none.

With `--lookup-ngram N`, a request whose last `N` tokens (the token it feeds next last) appeared
earlier in its sequence proposes what followed them then, up to its own width
(`--lookup-draft-tokens`: by default 31 on one device with device-resident GGUF experts, where a
verification of up to 64 columns keeps the text of decoding without drafts, and 7 elsewhere; at
most 63 there and 15 elsewhere, see
[Context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup))
whatever the MTP round drafts (`--draft-tokens`, or with
`--adaptive-mtp` the width the controller chose), in place of the MTP block's drafts; the MTP block drafts the other requests of the round, and none when every
request has such a proposal. The proposal is verified like any draft, so a wrong one costs speed,
not tokens. Its rounds are reported with the n-gram proposals (`ngram_rounds`).

With `--adaptive-mtp`, `--draft-tokens K` is the most drafts a round makes. The controller the
Qwen3.5 models use (see [Adaptive MTP](https://iamwavecut.github.io/ninfer-all/docs/server-drafting.html#adaptive-mtp)) picks each round's width from
the requests' measured draft survival and the round times it has measured at each width, but here
it goes down to one draft: the MTP block runs one step per draft, so a narrower round also drafts
less, where the Qwen3.5 models' drafts are ready before the round. Each step count has its own
draft-chain graph and each width its own verification graph, captured at startup. A round of
several requests drafts three steps at most ([below](#mtp-with-several-requests)).

### Drafted rounds

The kernels of a decode step and a verification that [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#drafted-rounds)
describes run here too; the drafts follow the verification on the device only where one GPU holds
every expert. The Coder IQ1_M release with host experts and the IQ4_NL table, the [two-turn coding
chat](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#speed-on-an-rtx-5090), one request, tok/s of the first and the second turn
before and now (2026-12-07):

| Card | Drafts | Before | Now |
|---|---|---:|---:|
| RTX 5090, 600 W, Core i9-14900K | none | 174.2 / 174.5 | 179.3 / 180.0 |
|  | automatic | 288.0 / 271.8 | 294.8 / 293.5 |
| RTX 4090, 450 W, Threadripper PRO 3955WX | none | 103.8 / 102.1 | 105.2 / 106.8 |
|  | automatic | 174.6 / 169.3 | 186.7 / 165.0 |

The texts differ between the builds. The RTX 4090's second turn with drafts kept 143 of 448 of them
against 154 of 400, so it ran 2.5% slower on rounds that were 8% shorter.
`ninfer-perplexity` over the first 40,000 bytes of `wikitext/00.txt` with INT8 KV gives a mean NLL of
1.440785 before and now, with host and with disk experts.

### MTP with several requests

With device-resident experts, an MTP verification keeps the vector arithmetic of a decode step, so
that a request's text does not depend on the others. Two requests draft up to three tokens each and
three or four one each, eight columns in total. Five to 32 draft one token each where GGUF
experts on one device verify up to 64 columns with a decode step's bits, and decode in plain steps
elsewhere. A lone request keeps its configured width. The limit does not apply to DFlash2 or DSpine.

There, requests that cannot draft (a step of a structured answer, the end of a reasoning block) also
share the pass of those that do, and a request that has copied at least 48 tokens from its context
verifies up to 31 more of them, as many as the round's 64 columns allow
([Context lookup](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#context-lookup)).

A round of several requests verifies their anchors and drafts in one pass. With host experts and a
CPU share, the CPU computes missing experts of a pass of up to eight tokens, and of a pass of up to
64 tokens those with at most eight pairs ([the CPU share](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-cpu-share)); a wider pass copies
every missing expert to the GPU. The automatic drafting therefore keeps a round of several requests
within 64 tokens, which eight requests drafting four tokens each (40 tokens) stay within. On an RTX
A6000 (two Xeon E5-2699 v4 sockets with a 10.56-CPU quota, the Q2_0 release's host experts with a 12
GiB cache filled from the text layers' routing profile, `--max-concurrency 8`, the automatic
drafting with the release's DFlash2 drafter; 256 greedy tokens a request after a short prompt, two
runs a cell and six for eight requests without drafts, 2026-11-11), in aggregate tokens per second:

| Requests | Without drafts | Four drafts a request (the default) | Rounds of at most eight tokens |
|---:|---:|---:|---:|
| 1 | 50.5-66.3 | 83.1-105.1 | four drafts |
| 2 | 72.2-79.5 | 94.6-105.6 | 94.6-101.6 |
| 3 | 82.4-89.3 | 104.4-108.9 | 92.1-95.6 |
| 4 | 90.0-93.3 | 107.3-116.7 | 97.7-102.5 |
| 8 | 85.3-101.0 | 114.0-118.6 | 97.1-100.8 |

Rounds of at most eight tokens leave three drafts a request for two requests, one for three or four
and none for five to eight. With every expert of 9- to 64-token calls on the matrix kernel and that
bound, the default drafting had decoded 81.6-106.3, 91.0-103.2, 93.6-96.3, 92.3-104.0 and 93.8-100.4
tokens/s at one, two, three, four and eight requests on this host.

Greedy answers of concurrent requests depend on which requests share each round, which varies from
run to run, so they are not reproducible bit for bit: on the RTX A6000 above, answers of two to
eight requests, with or without drafts, differed between two runs of one build in some cells and
matched in others. A lone request's answers matched in every run.

With `--adaptive-mtp` the controller picks the width of a lone request's round. A batch drafts
until each of its requests has reached the floor or the round's width, so a round of more requests
with the controller's widths (up to eight drafts, the floor 0.5) ran nearly every step for all of
them and gave 0.89 and 0.91 times the speed without drafts at four and eight requests; the packed
plan then left drafts unverified, and once kept 18 of 555 at two requests. A round of several
requests therefore drafts three steps at most, each request verifying its drafts up to the floor:
on an RTX 4090 with Q2_0 host experts and the automatic cache (2026-11-03, when the CPU shared
any missing expert of verifications of up to 64 tokens), 1.16, 1.14, 1.09, 1.02 and 1.08 times the
speed without drafts at one, two, three, four and eight requests.

With disk experts a layer reads the experts its cache lacks before it runs, and a verification's
drafts route to experts of their own: three drafts every round gave 0.91, 0.82 and 0.64 times the
speed without drafts at one, two and eight requests, so the Engine drafts for disk experts only
under `--spec mtp`.

## DFlash2 speculative decoding

`--spec dflash2 --draft-tokens N` (1 to 7) decodes with the DFlash2 drafter of an artifact that
carries it ([Convert](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#convert)); without it the engine refuses to start, and the MTP block, if the
artifact has one, is not loaded. The drafter is five sliding-window layers of the model's width
conditioned on the model's own states: after each of blocks 5, 15, 25, 35 and 45 the mean of the
four hyper-connection streams (the feature the drafter's config names,
[`target_feature`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#qwen38-flash-next)) is kept for every committed position and projected into each
layer's ring of the last 2,048 positions (40 MiB a request). A round proposes all N drafts in one
pass over the last token and N masks, through the model's head and a selector that walks the 16
likeliest tokens of each position. The model verifies them as it verifies MTP's drafts, with the
same acceptance, so every committed token is the model's own draw. `--draft-min-p P` verifies up
to the first draft whose selector confidence (its weight among the 16) is at or below P. A single
request's proposal and its commits run from CUDA Graphs captured at startup. `--lookup-ngram N`
proposes from the context in place of the drafter as it does under MTP; `--adaptive-mtp` picks
a lone request's draft width up to `--draft-tokens` from measured survival and round time, and
pipeline stages are refused. The drafter's mathematics is in
[DFlash and DFlash2](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dflash.html#qwen38-flash-next).

`--spec dspine --draft-model PATH --draft-tokens N` drafts instead with a
[DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter trained for this model, up to its block less one: through
the same features, ring lanes, rounds, acceptance and `--draft-min-p`, with DSpine's block and code
bridge, on one device or under tensor parallelism. No DSpine drafter for Qwen3.8-Flash-Next is
published yet.

Without `--spec`, an artifact with the drafter and host experts on one device drafts four tokens a
round with `--draft-min-p 0.7`; over pipeline stages its MTP block drafts instead. On an RTX 3090
with host experts (EPYC 7K62, 96 CPUs; 256 greedy tokens after a code prompt and after a prose
prompt, and the answer to a 144-token prompt; the mean of two runs) that decoded 92.3, 77.9 and 58.2
tokens per second with the IQ3_S release, 1.10, 1.06 and 1.17 times the MTP block's automatic
drafting, and 122.4, 93.7 and 113.8 with the Coder IQ1_M release, 1.19, 1.09 and 1.15 times MTP and
1.72, 1.31 and 1.59 times without drafts. Every answer matched decoding without drafts. Seven drafts
with the floor 0.8 decoded within 5% of four (1.13 times MTP in geometric mean, as four) while
verifying 68-73% more drafts. A round of several requests verifies at most 64 tokens, within which
eight requests draft four tokens each ([MTP with several requests](#mtp-with-several-requests)), and
on one GPU with device experts the engine measures the proposal and verification costs at
startup. For one request with a positive confidence floor it evaluates every width up to the
configured limit. At each round it uses the drafter's confidence and recent acceptance to choose
the width with the most expected tokens per second within that floor. A zero floor keeps the
configured width for a single request. With several requests it chooses from the measured batch
widths ([measurements on Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-drafting.html#dflash2-drafting)); concurrent answers to one prompt
can differ from run to run with or without drafts.
`--lookup-ngram 3` beside seven drafts decoded 85.9, 76.4 and 49.5 tokens per second on IQ3_S, below
the drafter alone. Under tensor parallelism over two RTX 3090s (Q2_0, device experts, which draft
only under `--spec`), four drafts with the floor 0.7 decoded 1.46, 1.21 and 1.24 times as fast as
without drafts after the three prompts and 1.43 times after a 9,741-token document (MTP's three
drafts 1.47, 1.18, 0.98 and 1.26), and every answer matched decoding without drafts, where MTP's did
not.
