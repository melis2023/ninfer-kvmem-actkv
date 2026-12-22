# Engine architecture

Use this guide to trace a request from input to publication. It describes the common boundaries and
the Qwen3.5 Engine worker. Follow [model guides](https://iamwavecut.github.io/ninfer-all/docs/#model-artifacts) for family-specific execution.
See [resource scheduling](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html) for admission proofs and
[paged KV storage](https://iamwavecut.github.io/ninfer-all/docs/maintainer/paged-kv-cache.html) for physical state.

## From weights to execution

```mermaid
flowchart LR
    A["Source and recipe"] --> B["Converter"]
    B --> C["v3 or v4 artifact"]
    C --> D["Reader and binder"]
    D --> E["Model"]
    E --> F["Native parameters"]
    F --> G["Program"]
    G --> H["Engine"]
```

The [conversion recipe](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html) chooses sources, encodings, layouts and activation permissions.
The [artifact layer](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html) resolves references and materializes selected parents.
The architecture defines equations, logical shapes, layer order, input roles and state transitions.
A new training instance of an existing architecture can use the same path.

The immutable Model owns selected weights and resources. Bound parameters supply the exact native operands.
The frontend uses tokenizer and template resources. Enable vision and one optional draft backend at startup.
Only selected features and shared dependencies need storage. Model code composes fixed operations.
Each [Op](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html) owns its math, allowed shapes, workspace and numerical checks.

Each Program owns mutable state, device allocations, workspace, context stores and CUDA Graphs.
Planning uses the selected shapes, types and [device profile](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html).
Keep graph addresses stable during execution. Never use another Program's workspace or mutable state.
For multiple GPUs, follow [layer placement](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html) or [tensor parallelism](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html).

## Execution boundaries

| Boundary | Owns | Handoff |
|---|---|---|
| Gateway | HTTP and CLI arguments, media acquisition, transport, cancellation and response formatting | Owning product input |
| Frontend | Template, tokenization, modality positions, output parsing, stop and reasoning rules | Prepared prompt and output session |
| Engine | Admission, scheduling, request lifetime and publication | Execution units and per-row decisions |
| Program | Reservations, physical state, model math and provisional results | Stable resource result or pending model batch |

The in-tree [Engine interface](../../include/ninfer/engine.h) serves CLI, HTTP and inference benchmarks.
The C++ product loads v3 and v4 `.ninfer` artifacts. Python tools convert and inspect weights.
Choose generation or offline causal scoring at startup. For [scoring](https://iamwavecut.github.io/ninfer-all/docs/perplexity.html),
`CausalScoreCore` runs windows serially with temporary empty state and main KV.
It bypasses requests, scheduling, continuations and cache replicas. Only scoring allocates scoring staging.

Flash-Next and Qwen4, Gemma 4, Flint, Mistral 5 Nano, Hy4-Flash, DeepSeek and Inkling use specialized cores.
Flint and [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) share
`SequenceCore` for scheduling, prefix storage, scoring and generation. Each has a separate
constructor, weight loader and executor. The executor owns the model state and draft operations.
Check [their caches](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families) before applying Qwen3.5 rules.
[Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) has a separate [action interface](../../include/ninfer/action.h) for cursor steps.

## Request lifetime

The worker is the single mutation owner. Callers submit input, request cancellation and consume published results.
A request can follow this path.

```text
Waiting
  -> Materializing
  -> Prefill
  -> DecodeReady | ControlReady
  -> TerminalPending
  -> Finished
```

A logical lane has a separate lifetime.

```text
Free -> Materializing -> Active -> TerminalPending -> Free
```

An execution row is temporary. Neither its index nor the lane identifies a persistent conversation.
Use owner and generation checks for handles. A session points to an eligible committed continuation.
A single generation handle retains capacity until the worker finishes the response and the consumer
finishes its wait or abandons the handle. Release that capacity once. A lane can become free earlier.

## Admission and fairness

The [scheduler](../../src/runtime/engine/scheduler.h) selects the waiting request, prefill work and decode membership.
It reads stable resource summaries. The resource manager chooses a logical checkpoint and retention plan.
The Program proves physical feasibility, reserves storage and executes the transition.

1. Observe completed units and cancellations at a stable boundary. Settle the prior resource transition.
2. Select the FIFO head. One-token reads can exchange their own queue positions.
   Sort by prompt tokens including branches minus 4,096 tokens per second waited.
   Keep other positions fixed. Disable reordering while the head has protection.
3. Prove admission from the selected source. Reject an impossible request if even a fresh start with all inactive cache released fails.
4. If active requests block the head, protect it and identify the donor set.
   Permit backfill only if the head can still start after those donors finish while the borrower retains its reservation.
5. Adopt the resource result before exposing the new lane. Never preempt an active request for a new arrival.

Revisit admission when the queue, lanes, staged prompts, transition outcome or resource revision changes.
A prefill boundary also gives waiting work a chance to enter. Statistics and ordinary decode progress do not require a catalog scan.

### Prefill and decode

Prefer the shortest runnable remaining prompt. Give priority to a lane skipped `kPrefillMaxSkip` times.
Concurrent prefill can combine eligible final text chunks within `prefill_chunk`.
Capture, exact taps and draft work constrain sharing. Each grammar uses its own mask.
Branch reads keep their segments together and exclude other lanes. Clear staged membership on completion, settlement or cancellation.

Specialized cores can share projections across prompt pieces while keeping attention, rings, convolution,
Engram history and recurrent state separate. Media, branches and drafter constraints can force a separate pass.
See [request scheduling](https://iamwavecut.github.io/ninfer-all/docs/scheduling.html) for controls and exceptions.

When decode work exists, run decode or control units before another prompt chunk.
Scale `decode_rounds_per_prefill` to the chunk length, with at least one round.
Zero derives the rate from `prefill_chunk / 64`. One alternates the units.
A decode round packs exactly the ready requests. Speculation uses the same scheduler.
Concurrency limits active requests. It does not divide shared KV equally between lanes.

## Commit and publication

A **resource transition** seals a plan against the current revision, transfers or releases physical objects,
and returns one complete result for adoption. Allow only one global topology change at a time.
An abort also yields an authoritative result. The manager must adopt it before scheduling another transition.

A **model unit** freezes membership and returns a `PendingBatch` with provisional tokens,
produced extents, execution metadata and Program-owned provisional state. Preview each row in the frontend.
Consume the entire batch once with `Program::commit` or `Program::abort_pending`.

```text
1 <= accepted_tokens <= produced_tokens
nonterminal -> accepted_tokens == produced_tokens
terminal    -> accepted_tokens may be a produced prefix
```

A cancelled row accepts zero tokens. Commit or roll back the corresponding main and draft KV,
recurrent state, RNG and speculative state together. Resolve relative execution offsets against the row's base frontier.
Update the resident prefix digest with its execution provenance. On failure discard the output preview.

```text
Frontend preview
  -> Program commits accepted model state and resident prefix execution provenance
  -> terminal resource result, when required
  -> generation budget and scheduler accounting
  -> OutputSession commits preview
  -> publish stream/aggregate event
```

[Recurrent replay](https://iamwavecut.github.io/ninfer-all/docs/maintainer/replayssm-gdn.html) can return after enqueueing the fold on the Program stream.
Keep subsequent users on that stream. Synchronize before reusing pinned ingress for a terminal DFlash append.
Report asynchronous failures at synchronization.

### Completion and cancellation

Reserve a publication slot at activation. On a normal terminal transition, retain a complete checkpoint or release the sequence.
Adopt the result, update the session index if eligible and free the lane. Fall back to release if retention cannot complete.

| Cancellation point | Action |
|---|---|
| Waiting | Finish without creating physical state. |
| Materializing | Abort and adopt the resulting resource state. |
| Active | Wait for a stable unit boundary and release the sequence. |
| Pending batch | Cancel that row or abort the whole batch. |
| Committed, awaiting adoption | Adopt first, then settle the request. |

Never change an in-flight mapping or publish an incomplete checkpoint.

## Failure boundaries

Reject timeouts, overload, invalid input and infeasible requests locally before mutation.
A mismatched owner, generation, membership or incomplete transaction invalidates shared state.
Do not treat such failures as cache misses.

On a recoverable host exception, synchronize the device, settle pending transactions, release active state and clear the cache.
Fail active and materializing requests. Keep untouched waiting requests. Resume only with no open transaction
and zero physical device and host state and KV usage. Reinstall pinned prompt grafts before serving.
Count recoveries in `RuntimeStats::engine_recoveries`.

Latch the Engine unavailable if cleanup or graft restoration fails, or after eight consecutive recoveries followed by another failure.
The [recovery counter](../../src/runtime/engine/worker_recovery.h) resets after a successful unit or a gap of at least 30 seconds.
Fatal CUDA errors end the process. The [device wait monitor](../../src/core/device_wait.h) covers waits,
implicit synchronization and a separate probe for recently active devices. See [stall detection](https://iamwavecut.github.io/ninfer-all/docs/memory.html#device-stall-watch).

For nonfinite logits or a token outside the public vocabulary, report `NumericalFailure`.
An ordinary decode row can commit zero tokens and release its sequence while other rows commit.
An invalid prefill can contaminate snapshots. For that case or a context transaction, recover the shared worker.
Specialized cores that store prefix images drop entries derived from the failed prompt and fail the affected request.

## Source ownership

| Change | Entry point |
|---|---|
| Device primitives, storage and transfers | [Core](../../src/core/) |
| File framing, descriptors and materialization | [Artifact](../../src/artifact/) |
| Closed mathematical operations | [Contracts](../../include/ninfer/ops/) and [implementations](../../src/ops/) |
| Configuration, binding, frontend and Program | [Models](../../src/models/) |
| Shared value types, requests and lifetimes | [Public headers](../../include/ninfer/) and [runtime](../../src/runtime/) |
| Inputs, media and protocols | [Product](../../src/product/), [media](../../src/media/), [HTTP](../../src/serve/) |
| Conversion and writing | [Converter](../../tools/convert/) and [artifact tools](../../tools/artifact/) |

## Structured output transaction

`StructuredOutputOptions` crosses the public Engine boundary as schema data. Frontend compiles it
with a tokenizer-specific XGrammar compiler and creates a request-owned `GrammarState`.
When Qwen stores call delimiters as special tokens, the frontend reserves half of the 256 MiB
grammar cache for each vocabulary. Only the tool vocabulary includes those delimiters.
Engine passes the same state through the base plan, admission plan, and request
control. Sequence/checkpoint/cache state never owns it. OutputSession previews on a fork and
moves the fork into the committed state only after Program commit succeeds. Cancellation before
output preview advances no grammar state.

CLI and serving use the shared product prompt adapter to expose an explicit response format and
schema as a leading instruction before preparation. It retains caller message contents and remaps
explicit cache boundaries if a system message is inserted. This aligns model behavior with the
constraint, especially when an automatic tool-call alternative remains available; enforcement
still belongs to the matcher. Requests without a format are unchanged.

The model frontend supplies its reasoning-close delimiter and native tool envelope. The text layer
composes these with the final JSON grammar into one matcher. Thus a candidate token, or a speculative
block, may cross from reasoning into tool calls or final JSON without an out-of-band phase switch.
The first reasoning-close delimiter ends unrestricted reasoning. Beside tools, the call opener of
Qwen's, DeepSeek-V4.1's and Hy4-Flash's markup ends it too, in the matcher and in OutputSession at
the same byte, so neither a call nor the end of the turn depends on a close marker the model left
out. The model's tool grammar uses
declared names and optional non-strict parameters in prompt declaration order. OutputSession also previews and
commits forced thinking-control tokens through the matcher; the injected closure cannot leave the
grammar in the reasoning phase. Framing and grammar state have identical rollback/commit ownership.

Program reserves vocabulary bitsets in its planned persistent device arena and owns pinned host
staging. Prefill sampling uses the mask installed with the request. An ordinary or MTP round
starts each structured lane's mask job (a fork of its grammar; MTP supplies the round's draft
prefixes, whose columns fill in parallel) on host threads before launch; a non-blocking upload
stream collects the jobs in a host function, uploads their columns and records an event, and the
round's graph waits on that event (an external event node) just before it samples, so the masks
compute while the forward pass runs. DFlash/DFlash2 must first generate device drafts: their graph
captures D2H draft transfer and a host function that starts the lanes' jobs from them, then target
verification, then a host function that collects the jobs and the H2D mask transfer before the
acceptance. Host functions call no CUDA API; they capture exceptions for rethrow after stream
synchronization and before any token can be published. All node addresses belong to Program and
outlive graph replay. A structured lane whose last masks took over 4 ms verifies no drafts (its
extent is zero) until they are cheap again. Its next mask then computes ahead: the Engine asks
`Program::structured_readiness` for every decode-ready lane before a round, which starts the
lane's job at its committed ledger frontier and leaves the lane out of rounds until the job is
ready; the round adopts the finished job instead of starting one. A job that fails, or runs over
5 s, ends that request with an explicit error.

Draft frames are compact at each round's actual proposal width, which may be narrower than the
maximum ngram/copy window. D2H staging must preserve the fixed host-row pitch used by the grammar
callback; a contiguous whole-frame copy cannot substitute for row-strided transfer. Graph replay
must retain this mapping for every compact row, independently of its physical lane.

SamplingConfig carries an optional bitset pointer and column stride. Column i describes the
grammar after drafts[0..i). The mask is applied before penalties and sampling filters. After an
illegal draft or EOS, suffix columns are unreachable and need no grammar traversal. Every reachable
mask must be nonempty. Raw-logit fast paths require a null mask. Draft proposal probabilities are
unchanged; target p is constrained and normalized before the existing p/q and residual calculation.
Existing KV, recurrence replay, token-count, and terminal-prefix commit rules remain authoritative.
