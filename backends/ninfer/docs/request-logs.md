# Server logs

Interpret startup memory, request timing and errors.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Locate an asynchronous CUDA failure

For one diagnostic run, set `NINFER_CUDA_STAGE_SYNC=1` before you start the process.
Repeat the failing request. Save the last `[cuda-stage]` lines and the first CUDA error.
Each line gives the worker's current GPU, the stage, the CUDA status and the source location.
For example, `verify.target` ends target verification and `verify.sample` covers the work
through sampling. A successful wait rules out unfinished work on that device up to that point.
An error can come from any stream on that device. A stage can include a graph or several kernels.

Use a fresh process after a device fault. Unset the variable before timing inference.
The additional waits serialize work and can change the timing of a race.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

Add `--request-log-jsonl profiles/bench/run/server.requests.jsonl` to the startup command to write
the log at that path.

Every line is one `ninfer_serve_request_log` schema-v30 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer (with `sampled_tokens`, the prompt tokens taken from
[earlier replies as sampled](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#the-tokens-of-earlier-replies)), cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | build version, artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities and switches, the rotation past the native window the Engine resolved (`engine.rope`: `type` `none`, `yarn` or `interpolation`, `factor`, `native_context`), n-gram drafting options, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, Host State/KV capacity and occupancy, KV sizing ledger, CUDA Graph allowance and measured cost, CUDA/GPU environment, redacted argv, and `arguments`: the redacted options the server runs with, its `--config` files merged under the command line ([launch configuration files](https://iamwavecut.github.io/ninfer-all/docs/configuration.html#launch-configuration-files)) |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, the number of distinct banned words (`bad_word_count`) |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, request-owned materialization cost/search diagnostics, thinking-budget application counters, reasoning-loop guard firing, answer-now closes, banned-word rewinds (`bad_words_rewinds`, `bad_words_dropped_tokens`, `bad_words_rewind_seconds`), [parks](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html#parking) (`kv_parks`), unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters including n-gram and draft-archive counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

To diagnose a slow continuation, start a separate server with `NINFER_PREFIX_DEBUG=1`.
Send two ordinary chat requests in sequence to the same loaded model. From the second completion
on, stderr shows a `[prefix-debug]` line. The structured log stays unchanged. The comparison
uses the previous prepared prompt followed by the generated IDs and the current prepared prompt.
It excludes startup warmup and grouped decision reads. Concurrent requests compare in completion
order, so isolate the conversation.

- `previous_prompt`, `previous_generated` and `prompt` are token counts. `common` counts identical
  leading IDs. `cached` counts tokens the Engine actually reused. `sampled` counts the prompt's
  tokens taken from [earlier replies as sampled](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#the-tokens-of-earlier-replies).
- `mismatch=prompt` or `mismatch=generated` gives the first differing pair (`previous_id`,
  `replay_id`) and its zero-based `offset` within that part of the previous turn.
- `match=full` means the new prompt starts with the entire previous sequence.
  `match=shorter_prompt` means the new prompt ended before any difference.
  The live state can exclude the last sampled token. Matching IDs alone do not establish that
  media, adapter scales or a checkpoint match.

The trace retains the previous turn's IDs in host memory and copies the prompt of each active
request. Token IDs can reveal private text. Remove the two IDs before sharing a trace and unset
the variable after diagnosis.

`request_done.materialization` is the context-cache decision committed for that request: predicted
immediate, future-loss and total nanoseconds (`predicted_now_ns`, `predicted_future_loss_ns`,
`predicted_total_ns`, and `initial_predicted_total_ns` before search); `targets_evaluated`,
`projection_work`, `planning_elapsed_ns` and `search_elapsed_ns`; `stop_reason`; `budget_exhausted`;
`selected_degradation_units` and `selected_maximal_fallback`; `best_reuse_prompt_tokens`, the most
prompt reuse any admission candidate offered regardless of the plan chosen (beside a `root` plan, 0
means no reusable prefix was found and a large value means the planner priced reuse out); and the
optional-search accounting
`first_improvement_ns` (or `null`), `incumbent_improvements`, `search_work`, `search_granted_ns`,
`search_renewals`, `search_discovery_used`, `search_overshoot_ns`, `search_stop_phase` and
`search_boundary_limited`. Stop reasons are `no_pressure`, `queue_exhausted`, `target_budget`,
`expansion_capacity`, `time_budget`, `insufficient_expected_gain` and `work_budget`; `time_budget`
means the wall or control allowance ran out, while a request too cheap to justify optional search
reports `insufficient_expected_gain`. Search phases are `none`, `setup`, `construction`,
`assessment`, `expansion` and `refinement`. Search is bounded and heuristic; these diagnostics do not
claim model or global optimality, and aborted planning attempts are not published. With the
environment variable `NINFER_MAT_DEBUG` set, admission also writes its raw inputs to stderr: a
`[candgen]` line for each catalogued checkpoint it did or did not turn into a candidate, and
`[mat-debug]` lines for each identity cost, fast selection, assessed target and denied search step,
the last with the gain and economic bound behind the denial.
`cached_prefix_tokens` and `restored_host_bytes` describe a hybrid prefix-cache admission.
`cached_prefix_tokens` is the longest prompt prefix held as cached KV
blocks, whether or not it was reusable: reuse also needs a state snapshot inside it, so a gap to
`prefix_cache_hit_tokens` is prefix lost to snapshot placement. `restored_host_bytes` is what the
admission copied back from the Host tier; those copies overlap the request's first prefill pass, so
their time is part of its prefill.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, empty non-string arguments omitted during normalization, schema-mismatched arguments
preserved for consumer validation, `duplicate_parameters_repaired`, and a stable fallback reason. A
parameter named more than once in one call keeps its last value, as in JSON object syntax, and
counts once in `duplicate_parameters_repaired` for each repeat instead of demoting the call to text.
`forced_call_closed` reports a forced call whose closing tag (`</tool_call>`, or `<tool_call|>` for
Gemma 4) the decoder supplied. When the strict
pass rejects a region, `recovered` reports that a recovery pass still produced calls from it (with
`recovered_call_count` the calls only that pass kept, those read without some of their closing tags
or brackets included), `malformed_call_reported` that an unreadable
call became a call to the reserved error tool, and `trailing_content_dropped` that text after the
last call was dropped. `recovered_from_reasoning` is true when the structured calls came from a
turn that ended inside its unclosed thinking. Fallback reasons are `none`, `malformed_structure`,
`invalid_tool_name`, `undeclared_tool`, and `trailing_content`. These counters contain no tool
arguments or generated text.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, and `accepted_per_position`, and under
`--adaptive-mtp` also `window_transitions` and `rounds_per_window`. Rates can be derived downstream
from raw token counts and seconds instead of rounded stderr strings. `ngram_rounds`,
`ngram_drafted_tokens`, and `ngram_accepted_tokens` are the part of `rounds`, `drafted_tokens`, and
`accepted_tokens` whose proposal came from n-gram copy drafting, and `ngram_archive_rounds`,
`ngram_archive_drafted_tokens`, and `ngram_archive_accepted_tokens` the part of those whose copy
source was the retained draft archive (see [n-gram drafting](https://iamwavecut.github.io/ninfer-all/docs/ngram.html)). The
`speculative.ngram_archive` object reports that archive at the end of the request: `enabled` when
the server has one (`--ngram-archive-mib`), `bound` when the request was bound to a draft session,
`published` when its input and output were published into it, `generation` as the session's latest
completed generation, `sources` and `session_bytes` as the bound session's retained source count and
bytes, `total_bytes` as the whole archive's bytes, and `sampling_seed` as the effective seed after
request-domain separation for a request that named a session, otherwise `null`.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the `residency` (`resident`, `overlay` or `cpu`),
the aggregate prompt and maximum-item token bounds plus encode peak and handoff layout/usage within
that same allocation; these bytes must not be added to `workspace.capacity_bytes`. The field is
`null` when Vision is disabled.
`cuda_graph_allowance_bytes` is the CUDA Graph memory the KV sizing reserved, and
`cuda_graph_measured_bytes` the Device memory graph preparation actually took at startup (`0`
without CUDA Graphs, `null` when no free Device memory was left to measure it by, as under WDDM
with the card full); the startup log warns when the second exceeds the first.

`server_start.engine` records `ngram_draft_window` and `ngram_min_match` (`--ngram-draft-tokens`,
`0` when n-gram drafting is off, and `--ngram-min-match`), the draft-archive budgets
`ngram_archive_bytes` and `ngram_session_bytes` (`--ngram-archive-mib`, `0` keeps drafting
request-local, and `--ngram-session-mib`), and `ngram_native_sessions`. Its `context_cache` object
records the resolved capacities and the `rolling_retention`, `release_diverged_checkpoints`,
`recency_eviction`, `value_aware_demote`, `kv_lease_growth`,
`endpoint_anchors` and `long_anchor_min_spacing_tokens` settings, the
cache `mode` (`hybrid` for the prefix tree
or `images` for the whole-image executors), the
`host_cache_budget_bytes`, and with the hybrid prefix cache a `hybrid` object with the resolved
snapshot slots, taps per request, tap ladder and minimum gap and whether the Host tier persists.
In tree mode `max_private_continuations` reports the number of public session slots,
which defaults to the lane count. Without an explicit limit the tree can retain other
histories for prefix matching. A null `max_shared_prefixes` means that storage alone
limits the shared checkpoints. Zero disables them.
With separate host limits, `host_state_slots` reports the image count limit and
`host_kv_capacity_bytes` reports the requested byte limit. A null count lets the
whole-image store use all available pages. The tree includes state padding in its total.
A null `max_long_anchors_per_continuation` lets the cache choose its history budget.
A null `long_anchor_min_spacing_tokens` leaves message placement automatic.

`request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
`device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
`host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
`engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait, and
round count; `units` reports its prefill/control unit counts. In a compact batch every participating
request is delayed by the full round, so these values explain request latency but **must not be
summed across concurrent requests**.

The JSONL file contains no generated response text and never records an API-key value; `argv`
replaces that value with `<redacted>`. The existing stderr summaries remain available for operators
but are rounded and are not the aggregation source. Console lines use local
`[YYYY-MM-DD HH:MM:SS.mmm] [level]` timestamps. Engine runtime diagnostics are ordinary records
prefixed `engine |` that `--log-level` filters: the device route profile the Engine installs and a
calibration it runs are `info`; an ignored or unsaved profile, recovery from out of memory or,
with `--recover-invariant-failures`, from a broken invariant, and context stores rebuilt after it
are warnings; a worker crash or repeated recoveries that fail every pending request are errors.
When startup stops because the device runs out of memory while the runtime initializes or prepares
CUDA graphs, a second error line names the options that size the requests' state, KV and workspace
(`--max-concurrency` and `--max-context`; `ninfer` names `--max-context`). OpenAI Responses, OpenAI Chat, and Anthropic
generation requests receive a request ID when they enter synchronous preparation. Successful
preparation produces `request_start`; a preparation failure produces `request_rejected` without a
matching start. Later generation failures produce `request_error`. Schema/model validation
rejections before preparation and token-count-only calls are not measurement requests and do not
receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits, as each
Engine step ends. Qwen3.8-Flash-Next on one GPU computes a span of up to 16 prompt chunks (eight
with device experts) layer by layer in one step, and counts each layer's share of the span's tokens
as the layer is queued, so the intervals inside a span show its rate; Gemma 4, Flint and
Inkling 2 count a prompt span of host or disk experts (up to eight chunks) when it ends. `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `materializing`, `capture_pending`, and
`terminal_pending` fields are the Engine scheduler snapshot at the end of the interval. The JSONL
`context_cache` object reports selection, capture, transfer, COW, pressure spill, private/shared
owner degradation and eviction, private owner demotion to Host (`pressure.private_owners_demoted`, a
subset of `private_owners_degraded`), checkpoint drop, pressure search, budget exhaustion, maximal fallback, and historical-fork
counters as interval deltas; `occupancy` and `last_selection` are end-of-interval gauges. Materialization predictions are
request-owned and appear only on the corresponding `request_done` event. The top-level
`engine_recoveries` field is the interval delta of the worker-recovery counter described above; it
is not part of `context_cache` because a recovery is an engine-wide event, not a context-cache
operation.
`pressure.searches` counts plans accepted into Program resource transactions, including a transaction that later ends in
request-local abort; committed victim counters likewise report the resulting stable cache changes.
`salvage.published` counts cancelled requests whose live state was published as a continuation
endpoint at its last committed frontier, or, for a prefill whose live state cannot be (under MTP
before its last chunk), whose anchors were published as a continuation without an endpoint.
`captures.skipped` counts capture offers the Program declined because they were not physically
feasible: unlike `captures.aborted` it has no other trace, so it is the counter for silent retention
loss. `occupancy.device_main_kv_lease_pages` and `device_backend_kv_lease_pages` are the part of
`device_main_kv_pages` and `device_backend_kv_pages` that active requests hold as reservation but
have not yet written. `occupancy.device_kv_tokens` is the device KV's tokens in the families other
than the Qwen3.5-core models (0 there, where pages count it).

With the hybrid prefix cache, `context_cache.hybrid` is present once the cache has inserted a
block or holds a snapshot. `device_blocks` (Device-resident 64-token KV blocks), `evictable_blocks`
(those Device eviction may drop now), `tree_blocks` (blocks on the Device or Host), `snapshots`,
`host_capacity_bytes` and `host_used_bytes` are end-of-interval gauges; the rest are interval
deltas. The host byte gauges include both state images and KV. In the occupancy
fields, `host_kv_bytes` counts only blocks and tails. `host_state_slots` counts images.
`host_pinned_bytes`, in every family, is the memory the cache holds pinned: what its entries occupy
and what is free for more.
`snapshot_hits` counts admissions that resumed from a snapshot and `reused_tokens` the
prompt tokens they reused. `blocks_inserted` counts new tree blocks, `blocks_reattached` blocks whose
existing tree entry took a request's Device pages, and `blocks_duplicate` committed blocks the tree
already held on the Device, whose pages were released. `taps_created` and `taps_skipped` count
planned prefill snapshots published and dropped, and `endpoints_created` end-of-answer snapshots.
`host_image_writes`, `host_block_writes`, `host_image_restores`, `host_block_restores`,
`host_write_bytes` and `host_restore_bytes` count Host-tier write-through and restores, and
`host_copies_refused` the writes and restores left undone because the driver had no memory for the
copy (Windows and WSL2 with a full GPU). `host_pin_waits` counts the times a copy waited for the
Host tier to grow.
`evicted_blocks` counts Device block evictions, `host_snapshot_evictions` snapshots evicted from the
Host tier, `host_dead_reclaims` Host slabs reclaimed from KV that no snapshot can reach, and
`unbacked_node_losses` Device evictions of blocks with no Host copy, which remove them and the
blocks after them from the cache.

With Qwen3.8-Flash-Next and its n-gram table, `ngram_table` reports the interval's row reads:
`rows` the rows the passes addressed (16 a token), `resident_rows` those RAM served
(`ram`, `ram-hot`, or the `disk` row cache), `batches` the passes and `read_seconds` their read time
summed, `read_latency_us` the `p50` and `p99` of a pass's read as the upper bound of its
power-of-two histogram bucket, and `stalls` and `stall_seconds` the passes whose PLE layer waited
for its rows after the layers before it and the device time it waited.

With host- or disk-resident experts (Flash-Next, native Qwen3.5/3.6 MoE, Gemma 4), `experts`
reports the interval's routed (token, expert) pairs as `routes`, those served from a device slot as
`hits`, the pairs the CPU computed as `cpu_routes`, the experts copied into device slots as
`admitted`, the expert bytes copied to the devices as `transferred_bytes`, and the current number
of device `slots`. For native Qwen and Gemma, `admitted` and `slots` include the slots of layer
banks lent to the cache between prompts. Flash-Next's disk stream counts distinct expert visits
per layer call, while its host cache counts routed pairs. Compare hit fractions within a placement.

For the Flash-Next family, `cache_grown_bytes` and `cache_released_bytes` count elastic mappings
and unmaps. With staged GGUF host experts, `miss_requests` counts calls to the miss service.
`miss_service_ns` sums host service time, including the buffered reads measured by `miss_read_ns`.
`miss_read_bytes` counts those reads. `cache_read_bytes` counts separate buffered reads into the
cache and prompt transfer ring. The OS page cache can serve either. These byte counts exclude
direct I/O. Host service can overlap GPU computation. Other paths report zero for counters they
do not collect.

The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
mutually exclusive Host phases and their `total`; `device_wait_seconds` is separate.
`work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
`detail_subset_seconds` and `detail_invocations` expose admission, context-transaction, replica, and
stats-publication slow paths; these detail values are already contained in a top-level Host phase
and must not be added to `total`. Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. The stderr interval line shows only total Host milliseconds,
decode Host/device-wait microseconds per round, boundary, and maintenance; use JSONL for analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.
