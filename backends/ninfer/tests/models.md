# Tests with model weights

Select the test for the changed family or behavior. Set the artifact paths explicitly.
A skipped test gives no evidence about the model. For the build steps, see [Run tests](https://iamwavecut.github.io/ninfer-all/tests/#build-and-run).

## Load an artifact

The real loading test accepts an explicit artifact path and optional component selection:

```bash
./build/tests/ninfer_tests ninfer_qwen3_5_loading_real_test \
  --artifact out/qwen3_6_27b.ninfer --vision --speculative mtp --proposal optimized
```

Add `--host-only` to check semantic binding without uploading weights. This does not construct a
Program or establish native Op support.

## Prefix reuse and scoring

The C++ prefix/MTP integration test is separately opt-in because it loads the full artifact and
runs the real engine. It accepts Qwen3.6 and Qwen3.8 artifacts; its prompt-token goldens are kept
per model generation because each registers its own chat template:

```bash
NINFER_TEST_ARTIFACT=$PWD/out/qwen3_6_27b.ninfer \
  ctest --test-dir build -R ninfer_qwen3_5_prefix_real_test --output-on-failure
```

The causal-scoring integration test uses the same artifact variable and checks a full 1,024-column
score tile, overlapping target suffixes, and repeated-window State/KV isolation:

```bash
NINFER_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ctest --test-dir build -R ninfer_qwen3_5_score_real_test --output-on-failure
```

## Loop adapters

The loop adapter test ([loop adapter guide](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html)) takes a dense base and the overlay. It checks greedy
tokens byte for byte: CUDA Graphs against eager execution (plain, MTP, DFlash2 where the artifact
carries a drafter), also for four requests admitted together, pipeline stages cut at
layers 24 and 40 against one device, one pass with the adapter against the base model, and with
two or more `NINFER_TEST_DEVICE_IDS` tensor parallelism with graphs against eager execution; every
row continues a prompt from the context cache:

```bash
NINFER_TEST_ARTIFACT=$PWD/out/qwen3_8_27b.ninfer \
NINFER_TEST_LOOP_ADAPTER=$PWD/out/looped-qwen3.8-27b-adapter.ninfer NINFER_TEST_DEVICE_IDS=0,1 \
  ctest --test-dir build -R ninfer_qwen3_5_loop_real_test --output-on-failure
```

`ninfer_deepseek_v41_loop_real_test` takes a DeepSeek-V4.1 artifact and a loop adapter overlay
([Looped DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41)), the experts from the
artifact's files (`NINFER_DEEPSEEK_EXPERTS=host` pins them). It compares tokens and logits exactly:
one pass and, with `NINFER_DEEPSEEK_LOOP_ZERO` (an overlay with zero entry gates and up matrices),
two and three passes against the base model; CUDA Graphs against eager execution; a restored
snapshot, a verification's rows and the exact prefill tail against the runs they stand for; LoopCD
off against the adapter without it; and through the Engine a prompt with thinking off, alone and
after a LoopCD state in the context cache:

```bash
NINFER_DEEPSEEK_ARTIFACT=$PWD/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-ninfer-v3.ninfer \
NINFER_DEEPSEEK_ENGRAM_TABLE=$PWD/models/DeepSeek-V4.1-Flash-Engram-IQ4_NL-ninfer-v3.ninfer \
NINFER_DEEPSEEK_LOOP_ADAPTER=$PWD/models/Looped-DeepSeek-V4.1-Flash-v41-000060-adapter-ninferall-v4.ninfer \
  ctest --test-dir build -R ninfer_deepseek_v41_loop_real_test --output-on-failure
```

## Dexter actions

Dexter-1 runs from its artifact against the answers of the release's PyTorch model
([`reference.py`](models/dexter/reference.py) writes them in the environment of the release's
server). The pointer, the gesture and the status of a BF16 artifact may be a tenth further from the
release in FP32 than the release's own BF16 run, with no other choice of gesture or status; those of
an INT8 artifact 1.6 times as far, with one choice in a hundred its own. Each kind of step must
answer the same with the session's caches and without them:

```bash
NINFER_DEXTER_ARTIFACT=$PWD/models/Dexter-1-0.8B-INT8-ninferall-v4.ninfer \
NINFER_DEXTER_FIRES=$PWD/out/dexter-fires \
  ctest --test-dir build -R ninfer_dexter_real_test --output-on-failure
```

## Qwen MoE

Run the 35B-A3B MoE route independently:

```bash
NINFER_TEST_ARTIFACT=$PWD/out/qwen3_6_35b_a3b.ninfer \
  ctest --test-dir build -R ninfer_qwen3_5_moe_real_test --output-on-failure
```

## Flash-Next and Qwen4

Qwen3.8-Flash-Next runs end to end from a converted GSQ-RCO release. The generate test answers
fact prompts and a 4,463-token needle, decodes three sequences as one batch and from a restored
snapshot, and, where decode replays CUDA graphs, checks every token against eager decode;
sequences that take single steps in turn, which moves the graphs they share at every step, must
decode exactly as each did alone. With the MTP block it also decodes by speculative rounds, one
sequence and two at once, the two also with each row verifying its own number of drafts (none to
all), as the Engine packs a batch, and in turn, rounds alternating between them; after plain
steps of two sequences at once, which advance the MTP block without drafts, the rounds' drafts
must survive at least half as often as after a prompt. With host or disk experts on one device, a
prompt span that keeps the state at a cut inside it (as the Engine passes a shared prefix) must
give the logits of two calls split there bit for bit, plain, with MTP and with DFlash2, a state
equal byte for byte to the snapshot between the calls, and continue from that state and from its
image as the two calls did.
`NINFER_QWEN4_EXP_EXPERTS` picks `device`, `host` or `disk`, `NINFER_QWEN4_EXP_DEVICES` the pipeline
devices, and `NINFER_QWEN4_EXP_EXPERT_CACHE_MIB` the device expert cache of host or disk experts
(a 24 GB card's on a larger one); a model stored without its n-gram table takes the table artifact
from `NINFER_QWEN4_EXP_NGRAM_TABLE`:

```bash
NINFER_QWEN4_EXP_ARTIFACT=$PWD/models/flash-next-q2_0.ninfer \
NINFER_QWEN4_EXP_NGRAM_TABLE=$PWD/models/flash-next-ngram-table.ninfer \
NINFER_QWEN4_EXP_EXPERTS=host \
  ctest --test-dir build -R ninfer_qwen4_exp_generate_real --output-on-failure
```

Its Ops are also composed over a slice of the BF16 checkpoint against an FP64 golden.
The public Engine regression requires a text+ngram+MTP artifact and, by default, two 24 GiB GPUs.
It qualifies K=1/4/8/15 for output and thinking budgets, post-thinking sampling, penalties, seeded
repetition, JSON grammar and stop tokens, including three concurrent requests and cancellation.
It reports token differences from plain decode and serial batches; exact repetition holds the
execution configuration fixed. Independent Op suites qualify the arithmetic, including the
vector/matrix MoE boundary at T=8/9 and the wider verification batches.
It forces host images to spill, restarts the Engine, and verifies both restored continuation and
isolation between verify widths and table-enabled versus `--no-ngram-table` state:

```bash
NINFER_FLASH_NEXT_ARTIFACT=$PWD/models/flash-next-q2_0-mtp.ninfer \
NINFER_FLASH_NEXT_DEVICES=0,1 \
  ctest --test-dir build -R '^ninfer_qwen4_exp_engine_real$' --output-on-failure
```

`NINFER_FLASH_NEXT_STABLE_ONLY=1` compares the generated IDs and content logprobs of
four text requests against uncached serial generation with `--stable-prefill`. It checks
unmarked and marked prefixes across five prompt lengths, with TP on multiple devices.
`NINFER_FLASH_NEXT_PLAIN_BATCH=1` compares 16 simultaneous greedy requests with their solo
outputs on a Qwen4-35B-A3B GGUF conversion with GPU experts on device 0.
`NINFER_FLASH_NEXT_DMTP=/path/to/dmtp.ninfer` checks a Qwen4-35B-A3B target with MTP on GPU 0.
It compares two overlapping requests across the sliding window with plain greedy decoding.
`NINFER_FLASH_NEXT_CACHE_ONLY=1` runs the image spill/restore/isolation regression alone.
`NINFER_FLASH_NEXT_GDN_FP16=1` runs any of these checks with `--gdn-state-fp16`.

`NINFER_FLASH_NEXT_VIDEO=/path/to/clip.mp4` runs a tensor-parallel video request with the
streamed Vision tower and prefix reuse off. It cancels during prefill and injects a numerical
fault after prefill. The next request after each must reproduce the original token IDs and
log probabilities, and the first one the serial encoder's ([parallel items](#parallel-video-items)).

`NINFER_FLASH_NEXT_MEDIA_ONLY=1` runs the media prompt cache regression alone (needs an artifact
with Vision): a follow-up turn resumes past its image without encoding it again, a new image is
encoded alone after the reused prefix, a changed image is not reused, a restarted Engine restores
the media prefix from disk and continues as the live one did, and media requests draft with MTP.
It then runs three images under a `--vision-max-merged` of 256 tokens: they are encoded one a
round, the prompt steps stop where each next round starts, and the answer equals the one with all
three images encoded at once. `NINFER_FLASH_NEXT_EXPERTS=host|disk` places the experts and
`NINFER_FLASH_NEXT_VISION_RESIDENCY=overlay` streams the tower. On two 24 GB GPUs the Vision tower
does not fit beside every expert at the test's options; place the experts on the host there.
`NINFER_FLASH_NEXT_VISION_ONLY=1` compares the streamed Vision tower (`--vision-residency overlay`)
with the resident one: the same greedy tokens and log probabilities for one image and for three
whose merged tokens exceed `NINFER_FLASH_NEXT_VISION_MAX_MERGED` (default 640) together, so the
prompt prefills between rounds of media, each request reporting the items the streamed tower
encoded, and the three again beside a text prompt of four chunks;
`NINFER_FLASH_NEXT_VISION_TOKENS` sets the tokens each decodes (24), `NINFER_FLASH_NEXT_EXPERTS`
places the experts and
`NINFER_FLASH_NEXT_VISION_TENSOR_PARALLEL=1` divides the model over `NINFER_FLASH_NEXT_DEVICES`
(stages otherwise). On one device `NINFER_FLASH_NEXT_VISION_STREAM_KV=1` compares the towers
with 16,384 resident KV positions at a 32,768 context. The streamed tower shares the staging
copy's storage with device experts. `NINFER_FLASH_NEXT_NO_NGRAM_TABLE=1` runs any check without the n-gram table,
for checks that compare two runs of one model.
`NINFER_FLASH_NEXT_SHARED_ONLY=1` runs the shared-prefix tests. After a system prompt is cached,
four requests arrive together with the same new passage. Three must resume from the passage,
and the Engine must count each reused token once per request. Each greedy answer must match
a serial request with an empty cache and the same prefill boundaries. A request that disables
reuse must read no prefix and leave no cached session. Four agent prompts also share a passage
inside an unmarked message. Both groups check greedy tokens against independent serial answers and count the duplicate
KV positions saved.
Set `NINFER_FLASH_NEXT_SHARED_STREAM=1` for the four-sequence test with streamed KV
(32,768 positions, 16,384 resident). In the single-sequence test,
a second conversation with the first one's 1,100-token system message resumes from
the state kept at its end and decodes as on a fresh Engine, and with host or disk experts on one
device (`NINFER_FLASH_NEXT_EXPERTS`, `NINFER_FLASH_NEXT_DEVICES=0`) the first prompt's step passes
the system message's end instead of ending there, its question being wider than a narrow chunk;
with host experts the second conversation's short question, on a fresh Engine, is a step of its
own.
`NINFER_FLASH_NEXT_TENSOR_PARALLEL_ONLY=1` runs the tensor-parallel regression alone (the full
run ends with it when `NINFER_FLASH_NEXT_DEVICES` lists two or more devices): a 1,100-token prompt
of three chunks prefills with `--tensor-parallel` over those devices and decodes 8 tokens, whose
first is that of the same devices as pipeline stages wherever theirs leads by more than 0.1. Native
experts refuse tensor parallelism; the test then reports the refusal.
`NINFER_FLASH_NEXT_STAGES_ONLY=1` compares one device with the first two and with all the listed
devices as pipeline stages (an artifact that fits one device, MTP drafts included;
`NINFER_FLASH_NEXT_STAGES_PLAIN=1` leaves them out): prompts of up to eight chunks, alone, two at
once and with observed progress, give the same tokens and log probabilities.
`NINFER_FLASH_NEXT_CONFIDENCE_ONLY=1` runs the draft-confidence checks alone, one request at a time
on GPU 0 with host experts (with Qwen4-35B-A3B also one with device experts, which must take their
own automatic width and floor and draft); `NINFER_FLASH_NEXT_CONFIDENCE_BATCHED=1` adds three concurrent requests
whose rows verify at their own widths (with logprobs, at the round's width), with host experts when
`NINFER_FLASH_NEXT_DEVICES` names one device and resident on two. Each request is reported as SAME
or DIFF against plain batched decoding: with host experts a verification of more than eight columns
in all runs the general expert products, whose rounding differs from the decode products, so a near
tie may resolve otherwise. Three `--adaptive-mtp` requests at once must draft and finish. On one
device it then runs eight requests at once on the automatic expert cache, host experts drafting as
the Engine chooses and disk experts without drafts (as it chooses for them) and with three a round,
and requires the device memory taken after startup (`AUTO_CACHE ... grown_after_startup_mib`) to
stay within the 384 MiB the cache leaves free.
`NINFER_FLASH_NEXT_SAMPLING_ONLY=1` repeats the seeded K=1 request over three sequence slots,
with and without CUDA graphs, and reports the first differing token's top-logprob records.
`NINFER_FLASH_NEXT_LOOP_ADAPTER=PATH` runs every mode with a loop adapter overlay
([Looped Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/looped-flash.html#looped-qwen38-flash-next), or
[Looped Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen4.html#looped-qwen4-35b-a3b) with a Qwen4-35B-A3B artifact);
`NINFER_FLASH_NEXT_LOOP_PASSES` and `NINFER_FLASH_NEXT_LOOP_CD_OMEGA` set its passes and LoopCD
weight. `NINFER_FLASH_NEXT_LOOP_ONLY=1` runs the loop checks alone, comparing tokens and log
probabilities exactly: one pass against the base model, CUDA Graphs against eager execution, and
three passes with LoopCD 0.15 against 0, where a prompt with thinking off is unchanged (alone, beside
a prompt with thinking on in one batch, and after that prompt in the context cache, which it does
not resume from) and a prompt with thinking on changes.
On Linux, `ninfer_qwen4_exp_peer_copy_order_test` repeats that workload while delaying alternate
copies of the first prompt chunk's MTP embeddings from GPU 0 to GPU 1. It checks that the next
chunk cannot overwrite the source before the peer copy consumes it. The delay fixture assumes
this prompt's seven MTP cells and device order `0,1`; use that order for this test.

### Parallel video items

Run `ninfer_tests ninfer_qwen4_exp_engine_real` with `NINFER_FLASH_NEXT_ARTIFACT`,
`NINFER_FLASH_NEXT_DEVICES=0,1` and `NINFER_FLASH_NEXT_VIDEO` set to an MP4 path. Use a clip with at least two full 1,024-token windows
of equal geometry and set the matching table path or `NINFER_FLASH_NEXT_NO_NGRAM_TABLE=1`.
The test enables adaptive video and compares tokens and log probabilities with the serial encoder,
which runs when embeddings are reused. It checks recovery after cancellation and a numerical failure.

## Checkpoint slices and conversion

`tools/reference/fetch_slice.py` range-fetches the first blocks, embedding, final mixer, head and
the needed n-gram rows (`--exclude ngram_embedding` keeps the 102 GB table out), and
`tools/reference/qwen4_exp.py --layers 4 --head --out DIR/golden` writes the golden:

```bash
NINFER_QWEN4_EXP_SLICE=$PWD/fn_slice \
  ctest --test-dir build -R ninfer_qwen4_exp_slice_real --output-on-failure
```

`ninfer_qwen4_exp_ngram_writer_interop_test` converts a small sharded BF16 table with the
production Python writer, reads single-file and multipart artifacts through `NgramTableReader`,
and checks reordered and repeated GPU-decoded rows exactly against independently decoded
FP64 products rounded to BF16. `tests/convert/test_qwen4_exp_ngram.py` separately checks the
quantizer against a scalar codebook oracle, source-shard boundaries, digest stability and
invalid source metadata. It does not require the full 102 GB HF table.
The CTest launcher probes CUDA through the native test binary before importing the conversion
dependencies. A host without a usable GPU returns skip code 77 without requiring pytest or
PyTorch; a host with a GPU runs the complete conversion and decoding check.

`tests/convert/test_block_fp8.py` checks HF 128×128 E4M3FN expert matrices against an
independent FP64 codebook/block-product oracle with BF16 or FP32 scales, partial reads and
invalid representations. It also covers fused/split source selection for Qwen3.5 and
Flash-Next text/MTP. Running the file with a range-fetched checkpoint directory qualifies
its actual matrix values at two chunk sizes; `scripts/pods/fp8_source_checks.sh` combines
that real-source check with the affected converter suite.

## Token probabilities and stopping

Token log probabilities run through the public Engine on either family. The test checks that each
record spells its token's text and that the drawn token tops its distribution under greedy
decoding, that gathering them changes no generated token, that streaming, a stop string, three
requests decoded as one batch and a JSON grammar's mask all reach the records, that schemas with an
array, string or integer root constrain the answer from its first token, and that a request
without them gathers none. `NINFER_LOGPROBS_ARTIFACT` names the artifact, and the test is skipped
without it; `NINFER_LOGPROBS_NGRAM_TABLE` names a Qwen3.8-Flash-Next table artifact,
`NINFER_LOGPROBS_SPECULATIVE=mtp`, `dflash2` or `dspine` verifies the tokens in speculative rounds
(`NINFER_LOGPROBS_DRAFT_MODEL` names the DSpine drafter), and
`NINFER_LOGPROBS_CONTEXT_CACHE=hybrid` admits every request through the hybrid prefix cache.
`NINFER_LOGPROBS_DEVICES=0,1` selects a two-GPU layer pipeline:

```bash
NINFER_LOGPROBS_ARTIFACT=$PWD/out/qwen3_8_27b.ninfer NINFER_LOGPROBS_SPECULATIVE=dflash2 \
  ctest --test-dir build -R ninfer_engine_logprobs_real_test --output-on-failure
```

`ninfer_engine_stop_string_real_test` checks, for any model family, that a stop string changes no
token of the turn it ends, that the next turn resumes from the state where the stop string's match
began, and that this state is the one a turn limited to the reply's tokens before the match leaves
(without drafts the next turn's tokens are equal). The stop string is a piece of the reply that
begins at a space after a word where the reply has one, so the next prompt tokenizes the visible
text before it as the turn did. The test measures how far the next prompt repeats the turn's tokens:
where a template renders the reply anew (Flint and Gemma 4 with thinking off), no state of the
reply continues it and the test only reports the reuse. `NINFER_STOP_ARTIFACT` names
the artifact, and the test is skipped without it; `NINFER_STOP_NGRAM_TABLE` names a table artifact
(`off` runs the model without its table, as `--no-ngram-table`),
`NINFER_STOP_SPECULATIVE=mtp`, `dflash`, `dflash2`, `dspark`, `dspine` or `lookup` decodes the
reply in speculative rounds (`NINFER_STOP_DRAFTS` tokens; `NINFER_STOP_DRAFT_MODEL` names the
DSpine drafter), `NINFER_STOP_EXPERTS=host` or `disk` places the
routed experts, `NINFER_STOP_CONTEXT_CACHE=hybrid` selects the hybrid prefix cache,
`NINFER_STOP_KV=int8` or `sk4v4` an int8 or sk4v4 KV cache, `NINFER_STOP_DEVICES=0,1` the devices (pipeline stages, or
tensor parallelism with `NINFER_STOP_TENSOR_PARALLEL=1`),
`NINFER_STOP_THINKING=1` leaves thinking as the template has it and `on` turns it on, `NINFER_STOP_CONTINUE=1` continues
the stopped reply as the final assistant message in place of a new user turn,
`NINFER_STOP_PROMPT` replaces the first user message, `NINFER_STOP_TOKENS` sets the turn's output
limit (240), `NINFER_STOP_REASONING=1` puts the reply's reasoning in the next request's history,
`NINFER_STOP_RAW=1` sends the next request as raw tokens (the prompt's, the reply's before the match
and a few new ones, which repeats the reply under any template) and
`NINFER_STOP_BYTES` sets the stop string's length (14 bytes; 48 spans several rounds of drafts):

```bash
NINFER_STOP_ARTIFACT=$PWD/out/qwen3_8_27b.ninfer NINFER_STOP_CONTEXT_CACHE=hybrid \
  NINFER_STOP_SPECULATIVE=mtp ctest --test-dir build -R ninfer_engine_stop_string_real_test \
  --output-on-failure
```

## Sessions and request lifetime

`ninfer_engine_session_digest_real_test` checks, for any model family, that the session a
finished reply reports is the one its context-cache cell keeps: replies that output limits of
`NINFER_DIGEST_TOKENS` (24) to 35 tokens end, in every position of a speculative round, report the
digest of the prompt and of every generated token (without the last on the families with a core of
their own), `slot_states()` lists that session under the reply's slot at that depth, and a save
guarded by the reply's digest writes it; a reply that a stop string ends reports what its cell keeps
as well. After `Engine::clear_context_cache` no slot holds a session, and the same prompt is read
whole and answered alike. `NINFER_DIGEST_ARTIFACT` names the artifact, and the test is skipped
without it; `NINFER_DIGEST_NGRAM_TABLE` names a table artifact (`off` runs the model without its
table), `NINFER_DIGEST_SPECULATIVE=mtp`, `dflash`, `dflash2`, `dspark` or `lookup` decodes in
speculative rounds (`NINFER_DIGEST_DRAFTS` tokens, 3 by default), and `NINFER_DIGEST_DEVICES=0,1`
with `NINFER_DIGEST_TENSOR_PARALLEL=1` divides the model over two devices:

```bash
NINFER_DIGEST_ARTIFACT=$PWD/out/qwen4_35b_a3b.ninfer NINFER_DIGEST_NGRAM_TABLE=off \
  NINFER_DIGEST_SPECULATIVE=mtp ctest --test-dir build -R ninfer_engine_session_digest_real_test \
  --output-on-failure
```

`ninfer_engine_departure_real_test` checks, for the families with an Engine core of their own, a
conversation whose requests each change it before their last message: the second request departs
from the first inside an earlier message and keeps the state before that departure, and the third,
which departs from the second after it and too far back for a rewind, resumes at that state rather
than at the system prompt. `NINFER_DEPARTURE_ARTIFACT` names the artifact, and the test is skipped
without it; `NINFER_DEPARTURE_NGRAM_TABLE` names a table artifact (`off` runs the model without its
table) and `NINFER_DEPARTURE_EXPERTS=host` or `disk` places the routed experts:

```bash
NINFER_DEPARTURE_ARTIFACT=$PWD/out/inkling2.ninfer NINFER_DEPARTURE_EXPERTS=host \
  ctest --test-dir build -R ninfer_engine_departure_real_test --output-on-failure
```

`ninfer_engine_first_token_real_test` checks, on a real model of any family without structured
output, that requests which end their prompts in the same prompt pass each write their own first
token: eight raw prompts whose first tokens differ, each alone, then released together in three
rounds, then released while a longer prompt prefills so that they enter one pass.
`NINFER_FIRST_TOKEN_ARTIFACT` names the artifact, and the test is skipped without it;
`NINFER_FIRST_TOKEN_NGRAM_TABLE` names a table artifact (`off` runs the model without its table),
`NINFER_FIRST_TOKEN_EXPERTS=host` or `disk` places the routed experts,
`NINFER_FIRST_TOKEN_DEVICES` lists the CUDA devices and `NINFER_FIRST_TOKEN_STRUCTURED=1` turns
structured output on:

```bash
NINFER_FIRST_TOKEN_ARTIFACT=$PWD/out/inkling2.ninfer \
  ctest --test-dir build -R ninfer_engine_first_token_real_test --output-on-failure
```

## Shared KV page pool

`ninfer_engine_kv_page_pool_real_test` checks `--kv-page-budget` on a real model of a family with an
Engine core of its own: startup refuses a budget of one page and names the MiB of one whole
sequence; four greedy requests submitted together give the same tokens with separate caches and
with a pool of four whole sequences; with a pool of one whole sequence, each request alone gives the
tokens it gives alone with separate caches, also the first again after the others took its pages
back; and eight requests at once all finish (the test prints how many tokens agree with the
requests alone, with no criterion: the batches differ). `NINFER_KV_POOL_ARTIFACT` names the
artifact, and the test is skipped without it; `NINFER_KV_POOL_CONTEXT` sets `--max-context` (8192),
`NINFER_KV_POOL_TOKENS` each reply's limit (96), `NINFER_KV_POOL_KV` a `--kv-dtype` name,
`NINFER_KV_POOL_FILL` the sentences before each question (none; about 15 tokens each),
`NINFER_KV_POOL_SPEC` `mtp`, `dflash2` or `dspark` with `NINFER_KV_POOL_DRAFTS` drafts a round (4),
`NINFER_KV_POOL_BATCH_DRAFTS` the most of them in a round of several requests (0 for Muse Glimmer,
which divides such rounds by measured times, so a group's replies differ between two runs),
`NINFER_KV_POOL_EXPERTS` `host` or `disk`, and `NINFER_KV_POOL_NGRAM_TABLE` a table or `off`. The
sealed formats need prompts and replies of several pages of 64 tokens. The Engines run compiled
routes alone (`--device-profile off`), since routes measured at startup can differ between them:

```bash
NINFER_KV_POOL_ARTIFACT=$PWD/out/muse-glimmer.ninfer ctest --test-dir build \
  -R ninfer_engine_kv_page_pool_real_test --output-on-failure
NINFER_KV_POOL_ARTIFACT=$PWD/out/muse-glimmer.ninfer NINFER_KV_POOL_KV=sk4v4 \
  NINFER_KV_POOL_FILL=60 NINFER_KV_POOL_TOKENS=400 NINFER_KV_POOL_SPEC=dflash2 \
  NINFER_KV_POOL_BATCH_DRAFTS=0 \
  ctest --test-dir build -R ninfer_engine_kv_page_pool_real_test --output-on-failure
```

For Mistral 5 Nano with the experts on two GPUs, set
`NINFER_KV_POOL_TENSOR_SPLIT` to the relative weights of the visible devices starting at
device zero. Leave `NINFER_KV_POOL_EXPERTS` unset. A 16384-token context lets the warmup
prompt start at a nonzero offset and extend beyond one 8192-token chunk of KV rows.

```bash
NINFER_KV_POOL_ARTIFACT=$PWD/out/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  NINFER_KV_POOL_CONTEXT=16384 NINFER_KV_POOL_TENSOR_SPLIT=37,63 \
  ctest --test-dir build -R '^ninfer_engine_kv_page_pool_real_test$' --output-on-failure
```

## Excluded words

`ninfer_engine_bad_words_real_test` checks vLLM's `bad_words` on a real model of any family: of two
equal greedy replies, the second (which resumes the prompt from the same cached state as the next
request) is asked again with a string of it banned; the banned reply agrees with it up to the token
that holds the string's first byte, draws another token there and never holds the string; a fresh
request whose prompt carries the banned reply's tokens through the redrawn one continues as the
banned reply did (the test prints the agreeing tokens, with no criterion: prefill and decode round
differently); sampled replies and a reply asked to copy prompt markup never hold a chat bot's 43 tag
openers (the test prints what the model writes instead), nor do `NINFER_BAD_WORDS_CONCURRENCY` (8)
sampled copying replies at once. It prints both replies' times, and decode tok/s with and without
the openers at one request and at `NINFER_BAD_WORDS_CONCURRENCY` requests, interleaved, with no
criterion. `NINFER_BAD_WORDS_ARTIFACT` names the artifact, and the test is skipped without it;
`NINFER_BAD_WORDS_SPECULATIVE` (with `NINFER_BAD_WORDS_DRAFTS`, 2), `NINFER_BAD_WORDS_DRAFT_MODEL`,
`NINFER_BAD_WORDS_NGRAM_TABLE`, `NINFER_BAD_WORDS_EXPERTS`, `NINFER_BAD_WORDS_DEVICES` and
`NINFER_BAD_WORDS_THINKING=on` work as the stop-string test's variables do
(`NINFER_BAD_WORDS_NGRAM_TABLE=off` included), `NINFER_BAD_WORDS_KV=int8`, `rk8v4`, `sk4v4`, `sk4v2` or `sk2v2` selects the KV
format and `NINFER_BAD_WORDS_TOKENS` each reply's limit (256):

```bash
NINFER_BAD_WORDS_ARTIFACT=$PWD/out/gemma4_26b.ninfer NINFER_BAD_WORDS_SPECULATIVE=mtp \
  NINFER_BAD_WORDS_KV=rk8v4 ctest --test-dir build -R ninfer_engine_bad_words_real_test \
  --output-on-failure
```

Without `NINFER_TEST_ARTIFACT`, CTest marks these real Engine tests as skipped. Run GPU integration
tests serially. `NINFER_PREFIX_REAL_SCENARIO` selects a focused prefix scenario such as `vision`,
`pressure-resume` or `concurrent`; the default is `all`. These integration checks
use behavior and state accounting rather than another numerical path's generated tokens as a golden.
