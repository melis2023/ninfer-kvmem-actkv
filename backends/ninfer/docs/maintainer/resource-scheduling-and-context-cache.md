# Resource scheduling and context reuse

This chapter covers the Qwen3.5 checkpoint catalog (`ContextCacheMode::Legacy`).
The Engine and server have different defaults. For the server's block tree and taps,
see [hybrid prefix caching](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html). Other model cores can retain
[whole-sequence images](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#context-cache-of-the-other-families).

## Decision ownership

```text
Scheduler selects one request
        │
        ▼
ResourceManager enumerates candidates and compares targets
        │
        ▼
Program projects each complete target from real physical state
        │
        ▼
Program seals and executes one ResourcePlan
        │
        ▼
ResourceManager adopts one stable ResourceResult
```

The [scheduler](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html#admission-and-fairness) picks the request and owns fairness.
The resource manager owns logical histories, candidate selection, retention, session ordering and publication claims.
The Program owns state, typed KV, reservations, copies, feasibility and transaction settlement.
Only the worker may adopt a result. Until adoption, no other transition can change the topology.

## Capacity and accounting

```text
PhysicalCapacity = {
    Device StateImage slots,
    Host StateImage slots,
    Device page groups for each typed KV pool,
    Host KV arena bytes and allocator geometry,
}
```

Check every axis independently. Pool types and host extents are not interchangeable.
Count a shared physical object once. Removing two owners can free a page that neither removal would free alone.
Charge reservations for active growth and copy-on-write destinations even before allocation.

Project the complete target from current owners, aliases, writer claims and protected prefixes.
Check peak occupancy in operation order. A copy needs both source and destination until publication.
A plan that fits only after releasing its live source is invalid.
Changing the resource topology advances `resource_revision`. Reject stale plans and handles.
Ordinary token progress within a reservation does not require a full search.

## Continuations and checkpoints

```text
PrivateContinuation
├── exact target/token history
├── Main KV address space
├── optional backend KV address space
└── one or more immutable checkpoints
```

A valid checkpoint identifies the exact committed prefix and every state image and KV interval needed to resume it.
A device-ready checkpoint also has current device replicas for that coverage. A host-only image requires a restore.
Preserve immutability after publication. Only placement may change.

| Boundary | What can resume |
|---|---|
| Endpoint | The complete committed continuation |
| `TurnClosure` | History before a replaceable assistant suffix |
| `ResponseReplay` | History before opening a new generation |
| `LongAnchor` | An earlier stable point in a long prompt |
| `SharedStablePrefix` | An immutable prefix shared by different histories |

A digest narrows the lookup. Confirm exact tokens, media and execution identity before reuse.
Track changes to model inputs, positions, generated suffixes and execution settings.
The frontend identifies output reconstruction boundaries. The Program commits accepted-prefix metadata and resident identity together.
A request can opt out of reuse or publication. An explicit session key helps lookup but never proves identity.

### State images and KV

A state image captures the complete recurrent state at a frontier, including required backend state.
Charge a device slot and a host slot separately if both replicas exist.
Validate epochs and coverage before retiring an older replica. Do not mutate a checkpoint in place.
[KV pages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/paged-kv-cache.html) can share full immutable blocks. Fork a partial tail before writing.
Count main and draft address spaces separately even when one history owns both.

## Admission

Reserve the complete requirement before activation.

```text
required Device checkpoint prefix
+ remaining prompt growth
+ maximum effective output growth
+ target-defined provisional/speculative growth
+ State and partial-tail COW destinations
+ selected backend requirements
```

The optional growth policy guarantees the currently acquired window and the next step.
See [sequence lifetime](https://iamwavecut.github.io/ninfer-all/docs/maintainer/paged-kv-cache.html#sequence-lifetime) for the length limit at exhaustion.
Retained checkpoints cannot displace an active reservation. Reserve logical publication capacity in advance.
If terminal capture cannot produce a complete checkpoint, release the sequence.

When a protected FIFO head waits for donors, the Program must prove that a later borrower can stay active
while those donors finish and the head starts from scratch. Never assume that the borrower finishes first.

```text
hypothetical state =
    current stable state
    - protected donor active reservations after their terminal release
    + borrower full active reservation
    + head root materialization
    with all unprotected inactive cache releasable
```

## Candidate selection under pressure

Consider a fresh start, matching private continuations, compatible shared checkpoints and permitted captures.
A logical boundary is a potential capture point. It becomes a checkpoint only after the Program
supplies a stable candidate, the planner finds room and the worker adopts publication.
Treat active writers, borrowed pages, pending copies and outstanding claims as protected.

A complete target describes the following choices.

```text
selected candidate
selected source retained or consumed-to-active
every eligible owner retained or evicted
every surviving checkpoint and required coverage
every surviving State/KV Device/Host placement
logical publication destination
```

1. Check the no-pressure path. Obtain an exact projection from the Program.
2. Keep a correctness baseline that starts from the root and releases all unprotected inactive cache.
   Distinguish an infeasible isolated request from a temporary shortage.
3. Search a bounded set of alternatives. Shorten coverage, demote replicas, consume a private source or remove eligible owners.
   Preserve shared sources and protected prefixes. A reduced target cannot recreate a discarded owner.
4. Deduplicate equivalent targets. Use physical feedback for joint releases, partial tails, fragmented host extents and transient peaks.
   Ranking estimates cannot prove capacity.
5. Compare complete feasible targets deterministically. Keep the best known feasible plan if the search budget expires.
   The search has no global optimality guarantee.

### Work and future reuse

```text
Immediate =
    ordered transfer phases
  + remaining Text/Vision prefill
  + required State/KV copy work
```

Price the ordered phases with the [machine cost model](../../src/runtime/engine/context_cache/context_cost.cpp).
A suffix of S tokens after a prefix of B tokens requires `B*S + S*(S+1)/2` causal attention pairs.
Account separately for vision work, state copies and transfers in either direction.
The [portfolio model](../../src/runtime/engine/context_cache/context_portfolio_value.h) estimates lost future reuse across surviving owners.
Avoid charging the same reusable prefix twice. A fast restore can lose to recomputation if it evicts a more valuable prefix.

```text
J = price(Program machine work)
  + ResourceManager portfolio loss
```

| Result | Next action |
|---|---|
| `PermanentlyInfeasible` | Reject the request. An isolated fresh start cannot fit. |
| `TemporarilyBlocked` | Wait for a lane, protection, transaction or resource change. |
| `NeedsTransfer` | Execute the projected transfer or pressure stages. |
| `Ready` | Publish at this boundary. |

## Resource transitions

```text
ResourcePlan
  -> RunningTransaction
  -> ResourceResult
```

Seal a plan against the current revision. Establish claims, allocate adoption capacity and pin live sources before mutation.
A transaction can span worker boundaries. Poll for completion without publishing partial state.

```text
HostReleases -> CopyPreparation -> CopiesInFlight? -> CopyPublication -> Committed
```

For every replica replacement, follow this order.

```text
destination reserved
  -> copy complete
  -> epoch/coverage verified
  -> replacement published
  -> old replica released when unreferenced
```

Commit publishes a complete destination. Abort must preserve a valid source, release temporary reservations and account for
every completed demotion or eviction. A completed safe demotion need not be undone. Adopt the resulting state in either case.
If the Program cannot describe a stable outcome, use [Engine recovery](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html#failure-boundaries).

### Cancelled prefill

A stable cursor of at least 1,024 tokens can qualify as an endpoint. MTP also needs the tail hidden state.
DFlash needs a current draft context. Otherwise the Program can retain an earlier complete capture.
Require an exclusive writer, no live endpoint, no pending offer and no unsettled fork.
Trim history, digests and KV to the deepest eligible checkpoint. Release the active image.
A continuation without an endpoint has disposable retention and cannot remain bound to a saved slot.
If the preconditions fail, clear the lane. `--progress-anchor-tokens` can provide checkpoints inside a long message.

## Session ordering

Assign each eligible request a monotonically increasing publication order.
Only a newer completion can replace a session binding. Keep a late result as anonymous cache or release it.
An abort can restore only a former binding for which it still holds the exact claim.
Handle generation protects object lifetime. Publication order resolves races between completed requests.

## Configuration and bounds

| Option | Resource |
|---|---|
| `device_state_slots` | Extra retained device images beyond the active lanes |
| `host_state_slots` | Complete host state images |
| `host_kv_capacity_bytes` | Packed typed host KV arena |
| `max_private_continuations` | Private owners, including all active requests |
| `max_shared_prefixes` | Shared immutable owners |
| `max_long_anchors_per_continuation` | Earlier checkpoints per private history |

Device state capacity is `max_concurrency + device_state_slots`. Size stores, descriptors and planning scratch before use.
Bound the target arena, hash table and assessments for each planning session.
The catalog bounds external markers at four, frontend candidates at three and the demand window at 32.
Disabling the cache removes inactive lookup and publication. Keep the active state and KV reservations.

Start with [Engine options](../../include/ninfer/engine_options.h), [logical claims](../../src/runtime/engine/context_cache/resource_manager.h),
[admission planning](../../src/runtime/engine/context_cache/materialization_planner.h),
[shared capture](../../src/runtime/engine/context_cache/shared_capture_planner.h)
and [physical projection](../../src/models/qwen3_5/program/planning/resource_projection.h).
