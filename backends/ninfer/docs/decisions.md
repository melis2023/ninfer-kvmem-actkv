# Typed decision API

Classify inputs and read probabilities for each available answer.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Typed decisions

`POST /v1/systemone` answers typed questions about a `state` in the shape of TypeSafe's System One
API, as llama.cpp, vLLM and Ollama serve it, and `POST /v1/decisions` takes the same reads in the
shape of OpenAI's Decisions API. The served chat model is the decision model: each question becomes
one prompt with a shared system instruction, the state, the question and its labeled options.
The server reads exact token log probabilities along each label without sampling an answer.
For yes or no it adds the probabilities of both capitalizations. It reads after an empty
`[THINK][/THINK]` block on Mistral 5, after empty reasoning on Flint and at the start of
the answer text on Inkling 2. Every family supports these reads without a startup option.

The System One route (including its `/v1/v1/systemone` alias) accepts plain JSON or a single
`Content-Encoding` of `gzip`, `x-gzip`, `zstd` or `deflate`. Both the encoded and decoded body
must fit `--max-request-mib`. An unsupported or stacked coding returns 415. An incomplete or
invalid compressed body returns 400.

```bash
curl http://127.0.0.1:8080/v1/systemone -d '{
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "payments and refunds", "shipping": "deliveries"}},
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
    "tone": {"type": "score", "instructions": "How upset is the customer?",
             "criteria": ["calm", "annoyed", "furious"]}}}'
```

The request takes `state` (a string, or JSON that the prompt shows as its compact text),
`questions` (an object of 1 to 200 question ids, each `{type, instructions, criteria}`, asked in
request order) and optionally `instructions` (context placed ahead of the state) and
`chat_template_kwargs` (accepted for compatibility; thinking stays off). A `choice` lists 2 to 255
options as `{name: description or null}`, a `score` 1 to 10 level descriptions lowest first, and a
`noul` takes no criteria or `{"true": ..., "false": ...}` descriptions. A choice of up to 26 options
uses `A` through `Z`. Wider choices use two decimal digits up to 100 options and three digits
above that. If the tokenizer groups digits, the server tries a letter and a digit, from `A0`
through `Z4` for 255 options. It checks every code before it renders the prompt. Each code
must have a distinct token path with one token per character. Each prefix needs one read.
For example, 40 letter-digit options need five reads, one for the first letter and one for the
digits after each of `A`, `B`, `C` and `D`. The probability of a code is the product along its path.
Unknown fields, `joint` reads and a thinking request are
refused with 400; `audio` and `videos` fields and audio data with 501.

Images and video need a model with a vision tower started with `--vision` (otherwise 501).
System One takes `files` and its alias `images` (arrays of sources), and the `image_url` parts of
a `state` made of chat messages (an array of `{role, content}` messages, or an object with a
`messages` array), which leave the state's text; `/v1/decisions` takes `input_image` parts
(`image_url`, optional `detail`) in its input messages. A source is an image or video data URL
(`data:image/...;base64,...`, `data:video/...`) or an image's HTTP(S) URL, which the server fetches
only with [`--media-urls`](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-urls). Each source is acquired once per request, before its
reads. Every read places the media, `files` first, then `images`, then the state's own, ahead of
the state, inside the part that the state's cache boundary closes; `state` may be left out of a
request about its media alone. `input_image.file_id` is refused with 400. A label of several
characters keeps the prepared images, their positions and their cache identity as its tokens are
appended. Each question's request holds its own copy of the acquired bytes; these copies,
including Runoff's extra requests, are bounded together at 512 MiB.

### Image boxes

System One also accepts `box` questions alongside `choice`, `noul` and `score`:

```bash
curl http://127.0.0.1:8080/v1/systemone -d '{
  "state": "a checkout screen", "images": ["data:image/png;base64,iVBORw0KGgo..."],
  "questions": {
    "visible": {"type": "noul", "instructions": "Is a checkout button visible?"},
    "button": {"type": "box", "instructions": "Where is the checkout button?",
               "criteria": {"step": 0.01, "aggregate": "mode"}}}}'
```

A box needs an image in `files`, `images`, the state's image parts or `conversation`. Its answer has
`type: "box"`, `box: {top, bottom, left, right}`, `confidence`, `aggregate`, and `edges`. Coordinates are fractions
of the whole image, measured downward and rightward from its top-left corner. Each edge is scored
on a grid covering 0 to 1. The optional `criteria.step` defaults to `0.01` and must divide that
interval evenly into 2 to 255 values. Like a choice's options, a grid of up to 26 values (a step of
0.04 or more) uses letters. Finer grids use the same decimal or letter-digit codes as wide
choices. The default step gives 101 values, from `000` through `100` or `A0` through `K0`.
`criteria.aggregate` is `mode` (default), `mean` or `median`;
the mean is snapped to the nearest grid point, ties to the lower point. Crossed edge pairs are
sorted. Each entry in `edges` reports `modal`, `mean`, `median`, the modal `probability`, and
`moved` when sorting changed that edge. Box confidence is the least concentrated edge's confidence:
one minus its expected distance from the mode divided by a uniform grid's mean distance from 0.5,
clamped to 0..1. Per-edge label masses and readout provenance are under `diagnostics.<id>`.

The normalized box shape follows [TypeSafe's Box primitive](https://docs.typesafe.ai/primitives/box);
the grid controls and the edge details are NInfer's extensions.
This route uses the `images` contract above, rather than TypeSafe's hosted asset-upload protocol.
One box expands into four coordinate questions, which count toward the 200-question read limit.
Wide grids require a read per trie node, so cost is not simply proportional to grid size.
Boxes use the existing vision preparation and context cache; no second model is loaded.
Their coordinates and confidence come from the served chat model, not a calibrated detector.
For an absent target a box still returns coordinates; pair it with a noul and apply the caller's
own visibility threshold. `/v1/decisions` keeps its existing choice/predicate/score contract.

### Read configuration and responses

Five settings change how the questions are asked, in both endpoints:

- `conversation`: an OpenAI chat completion request body (`messages`, and `tools` and
  `chat_template_kwargs` as the agent sent them). Its messages come first, rendered as that
  request's prompt is, with a cache boundary after the last message, so a session the context
  cache holds for the conversation serves every question, which then costs only its own tokens;
  the decision instructions, the state (optional with a conversation) and the question follow in a
  new user turn. The conversation's images and video are read as its request reads them.
- `layout`: `state_first` (the default) or `schema_first`, which puts the questions with their
  options ahead of the state, so the state comes last before the reply. A conversation keeps
  `state_first`.
- `debias: "l0"` (also `"cyclic_shift"`) rotates each unordered `choice` in `state_first`.
  It leaves other question types alone. Use either L0 or Runoff. The default is neither.
  For K options, L0 reads K cyclic listings, matches each probability to the original option
  and normalizes their geometric means (floor `1e-300` before taking logs). The first listing
  counts as one shift. Each listing needs all the reads for its label tree. With 30 choices
  and four reads per listing, a full cycle costs 120 reads. See `diagnostics.shifts_used`
  for the listing count on each question. Label mass is the mean across listings.
  - `canonical_order: true` sorts by option text, description and value before the first read
    and resolves ties in that order. The response keeps the original indices and values.
    The default uses the supplied order.
  - `max_permutations` (1 to 255) caps the number of listings at the smaller of this limit and K.
    Set it to 1 for a single read of the same ordering.
  - `adaptive_shifts: true` visits widely separated positions first. After each `adaptive_wave`
    listings (default 2), starting at `adaptive_min_shifts` (default 2), a question stops if
    the leading two options differ by at least `adaptive_margin` in mean natural log probability
    (default 8.5). Both counts accept 1 to 255. The margin must be finite and nonnegative.
    This can save reads but a partial cycle can retain position bias. By default L0 reads
    every listing up to the cap.
  - A recheck applies to the first listing. The combined answer determines whether to reason.
    Reasoning uses the base ordering once.
  - `prior` defaults to `"none"`. To counter a preference for a particular choice, set
    `"content_free"` or `"batch"`. The server divides each probability by the corresponding
    prior raised to `prior_strength` (0 to 1), then normalizes. Both operands have a floor
    of `1e-300`. Strength 0 skips the correction and any probes. Diagnostics report
    `prior_method` and `prior_strength`. Label mass still describes the original model reads.
    - `"content_free"` (strength 1) uses the arithmetic mean of three reads of the same
      listing with state `"N/A"`, `""` and `"[MASK]"`. These reads keep the instructions
      and question, omit media and conversation, and run before the shift's stopping test.
      This adds three label trees per listing, including the first one. When the model
      supports branched reads, these text probes can reuse memoized results even when
      the question includes images or video.
    - `"batch"` (strength 0.75) takes the arithmetic mean of the uncorrected L0 distributions
      after rotation stops and before reasoning. Each choice question contributes once,
      including the question being corrected. The group must contain at least two choice
      questions with identical typed options and descriptions in the same order after
      any canonical sort. Other question types contribute nothing. A skewed batch can
      suppress a genuinely common answer. No statistics persist across requests.
- `runoff: true` answers each `choice` by Runoff, whose answer does not depend on the options'
  order: every option is first judged alone as a yes-or-no read, the options are kept by
  decreasing odds of yes until they hold 99% of the normalized odds and number at least three,
  and those are compared in listings where each takes every position, their probabilities the
  geometric mean over the listings. An option outside that set keeps its pointwise probability.
  It costs one read per option plus one per kept option. It needs `state_first`.
- `recheck_margin` (0 to 1, default 0): an answer whose `margin` lies below it is read again alone,
  outside any shared pass, and that read is its answer, so near ties do not depend on what else ran
  with them.
- `reasoning_margin` (0 to 1, default 0) with `reasoning_budget` (1 to 65,536 tokens, default
  1,024): an answer whose `margin` still lies below `reasoning_margin` after any recheck is asked
  again with thinking on. The model reasons about the same question greedily in up to
  `reasoning_budget` tokens (the family's control span closes a reasoning cut short), and the
  labels are read exactly at the first token of the answer that follows, which becomes the answer:
  a read whose prompt is the question's, continued by the generated tokens up to that answer.
  `diagnostics.<id>.reasoning` then holds `tokens` (those generated before the answer),
  `one_pass_probabilities` (the answer without reasoning, in the question's option order) and
  `one_pass_margin`, from which a client can mix the two. A reasoning that reaches no answer leaves
  the answer as it was. Each such question costs a generation and a read; a lane's worth
  (`--max-concurrency`) of the generations run at once.

Start the server with `--decision-max-cot-share 0.25 --decision-cot-window 4` to allow at most
one reasoning pass in each four consecutive questions. The limit is off by default. It applies
across `/v1/systemone`, `/v1/decisions` and `/v1/decide`, including concurrent clients and all
models. After the first pass and any recheck, the server processes questions in execution order
(within each AnyJev group in input order). Confident answers also advance the window. The server
rounds the allowed count up, using the number of questions seen while the window fills. A window
of zero counts all questions since startup.

The server reserves slots before generation. A question without a slot keeps its first-pass
answer. A cancelled or incomplete generation still consumes its reservation. The AnyJev counters
measure completed answers with reasoning, so their share can differ from the admission limit.

The response holds `answers` by question id: a `choice` with the most likely option, its
`probabilities` by option (summing to 1) and `confidence`; a `noul` with `noul` (the probability of
yes) and the same `probabilities` and `confidence`; a `score` with `score` (the expected level index,
weighted by probability), the `legend` and `probabilities` by level index, and `confidence`. Every
choice/noul/score answer also carries `margin`, its most likely option's probability less the
second's, by which `reasoning_margin` or a client sends a near tie on to reasoning. With one score
level, the score is 0, its probability and margin are 1, and confidence is the model's probability
of the label `0`. Probabilities are the softmax over
the labels; `confidence` is the chosen label's probability over
the whole vocabulary, its share of the labels times `diagnostics.<id>.label_mass`, the probability
the model put on the labels at all. `diagnostics.<id>.argmax_is_label` says whether the model's most
likely token was one of the labels, and `readout` whether the labels were read exactly (`exact`) or
from the top alternatives (`top_k`, where a label outside them counts as likely as the least likely
alternative, its upper bound). `usage.input_tokens` sums the prompts of every read and
reasoning, and `output_tokens` counts one token per label read (including subsequent characters and
optional rechecks) and every token a reasoning generated.
The probabilities are those of a general chat model
under this prompt, not calibrated to any data. The Qwen3.5 family reads them from FP32 logits; the
other families' head logits are BF16, so two options such a model scores within one BF16 step (about
0.1 nat at these magnitudes) share one probability. The server returns HTTP 400 if the tokenizer cannot represent the labels for a question.

`POST /v1/decisions` takes OpenAI's request -- `input` as a string or user messages with string
content or `input_text` parts, `questions` as an array of `{type, name, instructions}` with
`choices: [{value, description}]` (string or boolean values, echoed with their type) for a `choice`
and `levels: [{label, description}]` for a `score` (2 to 10 levels); a `predicate` is a noul -- within the same
limits, and answers with `answers` in question order: a `predicate` with its `probability`, a
`choice` with `choice`, `probabilities: [{value, probability}]` and `confidence`, a `score` with
`score`, `probabilities: [{value, label, probability}]` and `confidence`, and every answer with its
`margin`; `name` is echoed, null for an unnamed question. `diagnostics` is an array in question
order with each answer's `label_mass`, `argmax_is_label` and `readout`, as System One's carries them
by id. `safety_identifier` is accepted and ignored; streaming, tools and refusal scoring are not
implemented.

### AnyJev compatibility

`POST /v1/decide` (including its `/v1/v1/decide` alias, with the same `gzip`, `x-gzip`, `zstd` and
`deflate` transport as `/v1/systemone`) exposes an AnyJev-compatible wire adapter backed by the same
decision executor across every model family. It accepts a single decision object or a batch
`{"items": [...]}` (up to 200 items, with optional top-level shared defaults) and returns either one
decision object or `{"decisions": [...]}` in input order.

```bash
curl http://127.0.0.1:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "state": "Customer: my package has not arrived.",
  "question": "What does the customer want?",
  "options": ["track_order", "refund"]}'
```

- **Supported modes:**
  - `kind`: `"choice"` (2 to 255 distinct options, using the same single-letter, decimal, or
    letter-digit codes as `/v1/systemone`), `"yes_no"` / `"noul"` (answers `"Yes"` or `"No"`, summing
    both capitalizations), and `"score"` (`first_level` `1` by default for 2 to 9 levels numbered
    `1..K`, or `0` for 2 to 10 levels numbered `0..K-1`, reporting expected `score`).
  - `level`: `"raw"` (default, single forward read), `"tacit"` (enables `adaptive: true`)
    or `"L0"` (enables cyclic shifts). An explicit `"raw"` item clears inherited reasoning,
    runoff, rotations and their prior. The server then applies the item's own `adaptive`
    and `debias` settings. A `"tacit"` item keeps inherited rotations.
  - `adaptive` (boolean) and `tau` (non-negative log-odds threshold, default `0.5`): when `adaptive`
    is true and the Pass-1 log-odds margin `ln(p1 / p2)` falls below `tau`, that item escalates to
    thinking within its own `reasoning_budget` (or alias `cot_max_tokens`, `1..65536`, default
    `1024`) and returns `route: "cot"`, `reasoning_tokens`, and `first_pass` if
    the model reaches its answer. Otherwise the server keeps the first read and reports
    `route: "one_forward"`. Only completed second reads count toward `escalated`.
  - `debias` accepts `"none"` (default), `"runoff"`, `"l0"` or `"cyclic_shift"`. L0 accepts the
    rotation settings above. Set `debias: "none"` to clear inherited rotations. The `adaptive`
    setting controls reasoning separately from `adaptive_shifts`.
  - Optional fields include `recheck_margin`, `model`,
    `instructions`, and `images` (image/video data URLs or HTTP(S) URLs with `--media-urls`).
  - Each item inherits the batch defaults independently. For example, `"images": []` removes
    inherited images from that item while keeping its state and instructions.
  - Batch items sharing identical `(model, state, instructions, media, debias, rotation settings, recheck_margin)` run
    their Pass-1 reads in shared-prefix passes while preserving each item's own
    `reasoning_budget`, `adaptive`, and `tau`. Mixed-model batches execute one model lease at a time
    so they never hold two leases concurrently on a single-slot server.
  - With `prior: "batch"`, the states may differ within a group. Each question keeps its own
    state for reads and reasoning. Model, instructions, media, rotation settings and recheck
    margin must still match. Each group needs two compatible choices or more (HTTP 400 otherwise).
  - `GET /v1/stats` returns cumulative AnyJev decision counters (`decisions`, `escalated`,
    `cot_share`), leaving the existing server-metrics `GET /stats` route untouched.
- **Not yet supported (returns HTTP 400 with an explicit message):**
  - `combine` (L0 always uses the geometric mean).
  - Request overrides `max_cot_share` and `cot_window` (use the server settings above), and `thinking_mode`.
  - `audio` and `videos` fields return HTTP 501 (matching `/v1/systemone`).

Every read of a request starts with the same system turn, context and state, and its prompt carries
explicit cache boundaries after the system turn and after the state, so the first read about a new
state resumes after the system turn. The reads of a request run as one branched read on one lane
(`Engine::submit_branches`): the state runs once, or resumes from the context cache, and each
question runs as a branch that sees only the state and itself, in shared passes that hold no
other request's tokens. On a Qwen3.5-core model the branches run as blocks of shared prefill
passes, up to 64 blocks and `--prefill-chunk` tokens a pass. On Gemma 4, Flint, Inkling 2 and Muse
Glimmer a pass holds up to 256 branches and 2048 tokens, each branch continuing the state in cache
slots of its own; on Flint, Inkling 2 and Muse Glimmer the state's last chunk runs in the first of
these passes, ahead of
the branches, when the first branch fits beside it, so a question about a new short state costs one pass. On
DeepSeek-V4.1 the branches run one after another, each from a copy of the state, the state's last
chunk first. On
Flash-Next a pass holds up to `--prefill-chunk` tokens: each branch's recurrent layers start from
the state at its end, and each layer's routed experts run over every branch's tokens at once, so a
routed expert the device cache lacks crosses the bus once a pass. The state's last chunk runs in
the first of these passes, ahead of the branches, when the first branch fits beside it: each layer
leaves the state at the chunk's end in a device snapshot as it finishes the chunk, the later
branches and passes start from that snapshot, and the context cache stores its image of the state
from it, so a question about a new short state costs one pass. A branch longer than a pass runs
alone from a device snapshot of the state, and so does every branch on a Flash-Next model whose
sparse-attention KV streams from host memory (`--kv-resident`). A request with media runs no
branched read, since a branch's prompt is its tokens alone: its reads go the way described next,
each preparing the same owned media through the frontend's bounded media cache while later reads
resume past them, and past the state, from the context cache. Continued label reads keep the
image's geometry and mRoPE positions. A Runoff choice adds a second
branched read for its listings, and `recheck_margin` one read per near tie. A Qwen3.5-core model split over several devices runs no branched reads, and on a
Qwen3.5-core model a branch holds at most `--prefill-chunk` tokens; there, when a question with
its options is longer, or with media, the first question runs alone and leaves the state in the context cache,
and the rest resume from it a lane's worth (`--max-concurrency`) at a time, each window submitted
as one group. The reads draft
nothing: under `--spec` the drafter runs over the state only up to its boundary, whose snapshot
keeps the drafter's state for generation requests, and over no question; Flash-Next runs no MTP
block over a read's prompt at all, and its cache images of such prompts serve only requests that
do not draft. The reads are disposable: a read supersedes nothing it resumed from, keeps no cache
tap or image past the state, the checkpoint catalog evicts the reads' own continuations first, and
they start no session lineage under `--derive-session-keys`. Gemma 4, Flint, Mistral 5 Nano, Muse
Glimmer, DeepSeek-V4.1, Inkling 2 and Flash-Next keep an image
of the state at its boundary in their host store when copying it back costs less than computing it
again, and requests submitted as one group are admitted together, so the first to reach the
boundary stores the state and the others resume from it.

The server keeps the records of the last 8,192 branched reads (about 1 KiB each), by the read's
whole prompt, its readout tokens and the alternatives it reports: a read asked again exactly answers
from its record without running, and a request whose reads all have one runs nothing on the Engine
(its `usage` still counts every read's prompt). A record is the read's answer as first read, beside
the questions of that request. A `recheck_margin` read always runs, alone, and keeps no record.

On an RTX 3090 with four lanes, Ternary Bonsai 2 27B answered one question about a cached state in
58 ms on a 370-token state and 85 ms on a 13.5K-token state, four in 0.10 s and 0.19 s, and sixteen
in 0.35 s and 0.68 s; the first question about a new 13.5K-token state took 5.4 s, the state's
prefill. Gemma 4 26B-A4B took 50 and 73 ms for one question, 0.08 and 0.16 s for four and 0.20 and
0.48 s for sixteen; Qwen3.8-Flash-Next (Q2_0, `--expert-residency host`) 0.31 and 0.34 s, 0.54 and
0.60 s, and 0.88 and 0.96 s, each branch pass copying the routed experts the device cache lacks;
about a new 370-token state, where the first pass runs the state's last chunk with the questions
that fit beside it, it answered one question in 0.88 s, four in 0.96 s and sixteen in 1.39 s, and one about a new
13.5K-token state in 6.0 s.
Sixteen questions asked again answered from the branch memo in 11-13 ms about the short state and
in 62 ms (Bonsai, Flash-Next) and 0.25 s (Gemma) about the long one, the time to render and
tokenize their prompts. Sixteen questions about a cached 2K-token state beside a streaming
256-token chat completion took 0.42 s on Bonsai and slowed the chat's decode from 89 to 79
tokens/s; 0.26 s on Gemma, from 204 to 177 tokens/s; and 0.89 s on Flash-Next, from 92 to 79
tokens/s. The SystemOne bench attached to issue #64 (160 cases of three questions, about 180 tokens
per read; `scripts/pods/decision_ab.py`) took 22.3-22.6 s with one client and 22.0-22.3 s with four
on Bonsai under `bf16`, `int8` and `rk2v4-e8`, 24.6 and 24.3 s under `--spec mtp`, 24.7 and 24.3 s
under `--spec dflash2`, and 22.3 and 21.9 s with the checkpoint catalog (`--auto-prefix-grid
--auto-long-anchors --derive-session-keys`); 21.0-23.1 s and 20.5-22.6 s on Gemma over the nine
`--kv-dtype` formats, and 22.9 and 22.5 s under `--spec mtp`; 143.8 s on Flash-Next under `bf16`
with one client.

A branch attends to the state through the KV cache, so its answer carries the cache format's
rounding, and the width of a pass changes how its kernels (and, outside the Qwen3.5 family, the
head's BF16 logits) round. On that
bench, against each question read as a request of its own, Bonsai's answers moved by at most 0.06
in probability under `bf16` and `int8` with no pick changed, and by 0.27 under `rk2v4-e8`, 5 of 480
picks; Gemma's picks changed 5 to 10 of 480 times under `bf16`, `fp8`, `int8`, `k8v4` and `rk8v4`,
13 to 30 under `rk4v4`, `nvfp4` and `rk4v4-e8`, and 85 under `rk2v4-e8`, where those requests
themselves change 97 picks between `bf16` and `rk2v4-e8`; Flash-Next's 9 under `bf16`, its answers
moving by at most 0.29. The moved picks are near ties both ways: of the bench's labelled questions,
those the requests of their own answered right and the shared passes wrong numbered 5 and 100 over
the measured configurations, and the reverse 3 and 85 (Bonsai, Gemma; a sign test gives p = 0.73
and 0.30). Answers do not depend on
what runs beside them: one and four clients gave the same probabilities on all three models, and
`recheck_margin` reads a near tie again alone. With the system turn the labels held 98-99% of the
first token's probability on Bonsai, where the user turn alone left 60-90%.
