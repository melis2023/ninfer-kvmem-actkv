# Hybrid cache admission

Trace cache records, prefix lookup, taps and state capture.

[Return to Hybrid prefix cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html)

## 5. Data model

### 5.1 Block key and exact identity

Block `b` of a prompt covers absolute positions `[64b, 64b+64)`.

```text
BlockKey(b) = ( parent NodeId,
                tokens[64b .. 64b+63],               // TokenId, exact
                extra = media_key(b) )               // 0 without Vision items and adapter scales
media_key(b) = a running hash, seeded with the prompt's LoRA adapter key (0 when every adapter
               scale is 0), over, for each Vision item whose token span overlaps block b and every
               earlier item (Vision changes later MRoPE positions via rope_delta):
               (content_digest[32], modality, grid, span begin/length)
lookup_hash(b) = xxh3_64(lookup_hash(b-1) || tokens || extra), lookup_hash(-1) = seed
```

- `lookup_hash` only selects a child in the parent's child map. A hit always compares
  `tokens` and `extra` exactly. A forced hash collision must not produce a false hit (tested,
  §13.1).
- Everything else that affects KV or state is fixed for the Engine lifetime: model artifact,
  KV profile, speculative backend, RoPE/YaRN options, control vectors. None of it is part of the
  key. Positions are a function of tokens and media, so they are covered by the key. A request's
  LoRA adapter scales are not fixed, so their key seeds `extra`
  ([adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-and-control-vectors)).
- A snapshot inside the first block hangs from the root, whose key has no `extra`, so a prompt with
  a nonzero adapter key neither publishes nor resumes from one.
- Thinking mode, templates, tools and roles are all rendered into tokens, so they need no key
  field.
- The Frontend computes `lookup_hash` for every full block during preparation, off the worker, and
  stores it in `PreparedPrompt::block_hashes`.

### 5.2 Nodes

The records below list the state the design keeps; `PrefixIndex`
(`src/runtime/prefix_cache/prefix_index.h`) holds it in its own layout.

```cpp
struct BlockNode {                      // host-side; stored in a slab-allocated arena
    NodeId   id; uint32_t generation;   // generation-checked handles
    NodeId   parent;
    uint32_t depth;                     // block index b; the node covers [64b, 64b+64)
    uint64_t lookup_hash, extra;
    TokenId  tokens[64];                // exact tokens (256 B)
    ChildMap children;                  // small open-addressed map keyed by lookup_hash
    // Residency
    int32_t  device_page[kMaxPools];    // per enabled pool; -1 when not device resident
    int32_t  host_slab;                 // -1 when not host resident
    Residency device_state;             // Absent | Resident | Filling(event)
    Residency host_state;               // Absent | Resident | Filling(event)
    // Liveness
    uint32_t active_refs;               // active sequences whose table maps this node
    uint32_t restore_pins;              // in-flight transfers reading/writing this node
    uint32_t live_snapshots_below;      // snapshots whose path includes this node
    uint64_t last_access_tick;
    IntrusiveLink device_lru;           // present iff active_refs==0 && device Resident
    IntrusiveLink host_dead;            // present iff live_snapshots_below==0 && no refs && host Resident
    SnapshotId first_snapshot;          // snapshots anchored here (intrusive list)
};
```

A node is only inserted when **all enabled pools** have committed all 64 positions of the block
(§7.6). A node may be device-only, host-only or both. A node with neither copy is deleted, along
with its subtree (§9.4).

### 5.3 Snapshots

```cpp
struct Snapshot {
    SnapshotId id; uint32_t generation;
    NodeId   anchor;                    // node of the last full block below frontier (root if F<64)
    uint32_t frontier;                  // F: the snapshot state is after tokens [0,F)
    uint8_t  tail_len;                  // F - 64*(anchor.depth+1), 0..63
    TokenId  tail_tokens[63];           // exact; only tail_len are meaningful
    // Tail KV (only when tail_len>0): one private, immutable page bundle
    int32_t  tail_device_page[kMaxPools];  int32_t tail_host_slab;
    // State image
    int16_t  device_slot;               // index into the D device snapshot slots, or -1
    SlabList host_slabs;                // ceil(image_bytes / slab_bytes) slabs, or empty
    Residency device_state, host_state;
    uint32_t restore_pins;
    SnapshotKind kind;                  // Tap | Endpoint | OutputBoundary | Boundary (§9.3)
    bool superseded;                    // §9.3
    bool branch_point;                  // §9.3
    // Host eviction (GDSF)
    double   gdsf_h; uint32_t freq;
    uint64_t last_hit_tick;
};
```

- **Tap snapshots** have `tail_len == 0`: frontier on a page boundary, KV fully in the tree.
- **Endpoint snapshots** are taken at request finish or cancel at an exact frontier. They own the
  partial last page, which moves from the finishing sequence without a copy.
- A snapshot is **valid** iff every node on `path(anchor)`, the tail bundle (if any) and the image
  each have at least one resident copy (device or host). Validity is maintained eagerly:
  removing the last copy of a node deletes its subtree's snapshots (§9.4).
- There is at most one snapshot per `(anchor, tail tokens)`. Publishing a duplicate is a no-op
  that refreshes recency.

### 5.4 Memory pools

- **Device KV pools**: unchanged geometry, plane order, block-table matrix and consumer views
  (paged-kv §3–§4, §6.4, §10–§11). A page group is in exactly one state: `Free`, `Active`
  (owned by one sequence, private), `Cached` (owned by a node or snapshot tail), or `Filling`
  (transfer destination). `available = free + evictable_cached`.
- **Main pool size**: automatic sizing keeps the capacity curve. In Hybrid mode the upper clamp
  `M_max = C·L` is removed (only the int32 token representation bounds it): pages beyond the active
  leases are cache-only device capacity. `ninfer-serve` defaults `--kv-capacity` to `auto` in
  Hybrid mode. Active admission still requires `M ≥ max(L, C)`.
- **Device state pool**: `C` active slots plus `D = device_snapshot_slots` snapshot slots in the
  existing slot-indexed layout (`ssm_states [128,128,Hv,C+D]` per layer, and so on). Snapshot slots
  are also the staging destination for taps (§7.4). Default `D = min(C, 8) + 2`, with or without a Host
  tier: one resident snapshot per live conversation, one staging slot, and one more for a shared
  prefix or another conversation. A Host tier smaller than the conversations it serves cannot
  stand in for the last one, since their images take the slabs their blocks need: in the replay of
  issue #222's workloads (§9.3; two lanes, four conversations of 8,900-token turns, KV k8v4),
  `C + 1` reused 0 % of the prompt tokens with a 1 GiB Host tier and 1.7 % with 2 GiB, `C + 2`
  27 % and 71 %. Over the whole replay `C + 2` cut the modelled prefill time by 5.5 %: by 27 % on
  the cases a 2 GiB tier changed, 8.7 % on those a 4 GiB tier changed (13 faster, 11 slower, by up
  to 43 %), and within 2 % with 8 and 12 GiB. The slot costs one StateImage of VRAM (about
  147 MiB for Qwen3.8-27B with MTP), which automatic sizing takes from Device KV. A default `D`
  yields to the KV capacity: when an explicit capacity, or automatic sizing's floor
  `M = max(L, C)` beside its headroom, does not fit beside `D` slots, the capacity resolver
  (`runtime/engine/kv_capacity.cpp`, from the per-slot bytes on the target's capacity curve) keeps
  the largest `D ≥ 1` that fits, the plan is built again with it, and startup logs the change. A
  given `D` is kept; a capacity that does not fit beside it fails naming `--device-snapshot-slots`.
- When you set `--device-state-slots` or `--device-snapshot-slots` below the lane count,
  idle lanes can lend their images to the cache. The index reserves entries for these images
  without allocating more states. With zero spare images, only idle lanes can retain a
  checkpoint on the GPU. Admission pins the matching image until
  activation commits. A cancellation before commit releases the pin. At commit the lane
  can take ownership of the frozen image and resume in place. An unrelated request can
  reclaim an unpinned idle image. For a tap, the cache can release a device image that has
  a complete host copy. Without a staging image, a tap can copy the state to host memory
  only at a committed frontier. The lane waits for the transfer before it writes again.
- **HostSlabPool**: pinned memory of at most `host_cache_bytes`, divided into slabs. A slab holds
  one block bundle: the Main page packed with its Host page layout, then the backend page at the
  next 4 KiB boundary; `slab_bytes` is that record rounded up to 4 KiB. A snapshot image uses
  `image_slabs = ceil(image_bytes / slab_bytes)` slabs, not necessarily contiguous (the image's
  packed byte `o` lives in slab `o / slab_bytes`), and a snapshot with a tail one slab more. The
  free list is an index stack, O(1). There is no fragmentation and no geometry check: capacity is
  `free_slabs`. A nonzero budget smaller than one snapshot plus one block is rejected at startup.
  The pool is pinned in chunks of whole slabs; a slab never crosses chunks. On native Linux a chunk
  is 64 MiB. Startup pins 512 MiB, and a thread (`HostPageFeeder`) pins the chunks after it, from
  `cuMemCreate` where the driver gives the CPU such memory: it holds no launch up, where
  `cudaHostRegister` held them for 8 to 28 ms a chunk (`HostPages::allocate_pinned`). Changes of the
  devices' memory maps do wait for it (71 ms beside 64 MiB allocations), so each chunk comes in 8 MiB
  pieces that let them pass first (2 ms at most). The
  pool asks for them ahead of the copies: at admission for the blocks, taps and endpoint that the
  active lanes can write, and at each `poll()` for 512 MiB beyond the slabs in use. Allocation takes
  the lowest free slab, so the slabs in use and the next ones lie in the pinned part. A copy that
  finds it short waits for the thread (`host_pin_waits`). When the host refuses a chunk, or it would
  leave the host less than 1 GiB of available memory, the index
  gives up the slabs without memory, separate image and KV capacities keep their shares of the
  rest, and it evicts within that. An import or a load of a saved tree has memory for all its
  entries before it takes the first; a disk read waits for its slabs while the lanes go on. Under
  WDDM, and with drivers that make no such memory (535), startup pins the whole
  budget, in chunks of at most 4 GiB (one very large pinned allocation can fail or stall there). A strided copy run joins consecutive
  pages only while their slab records share a chunk and advance by one pitch no larger than the
  device's maximum copy pitch. Any two records form a candidate run, so records in different
  chunks, or gigabytes apart in one, must be split explicitly. A 52 GB Host tier otherwise produced
  an invalid `cudaMemcpy2DAsync` that aborted the server.

### 5.5 Persistence (opt-in)

With `persistent_file` (`--prefix-cache-file`), the Host tier outlives the process. `ninfer-serve`
resolves the path to an absolute one at launch. It rejects a directory, a missing parent
directory, or `--host-cache-mib 0`, so an unusable location fails before any caching:

- **Save**, in the worker's orderly stop, which `Engine::stop()` or the Engine's destruction
  starts. `ninfer-serve` calls `stop()` on a confirmed Ctrl+C (a second press within 5 s,
  `serve/stop_control.h`), Ctrl+Break, `SIGTERM` or console close. Running and queued requests
  then fail as Unavailable at the next unit boundary instead of holding the stop until they
  finish; the worker answers them before the cleanup that saves, so no answer waits for the
  save. One more Ctrl+C exits at once without saving: through the shared
  `PrefixCacheSaveControl` (`HybridPrefixCacheOptions::persistent_save`) the save stops before
  its next slab or before the rename, deletes its temporary file and ends, and `ninfer-serve`
  waits up to 2 s for that before exiting. A save not yet begun never begins, and one still in
  the Device drain is not waited for. The console-close handler blocks while `main` unwinds, but
  Windows ends the process about 5 s after a close, which leaves the temporary file until the
  next save. Either way an unfinished save leaves the previous file in place.
  `Program::shutdown_cleanup` releases every lane first, so requests still in flight write their
  committed blocks through, and saves before the cleanup drops the cache. Every Host write
  lands, then every retained (not superseded, §9.3) Host-resident snapshot whose anchor path is
  Host-resident, and exactly those paths, are written parents first with their slab bytes (a
  temporary file renamed into place). Dead KV, superseded snapshots and Device-only content are
  not saved. A worker that ended on a fatal error saves
  nothing, so the previous file stays in place. A worker recovery (OOM or recoverable logic
  error) empties the cache like every cleanup, so a later save holds only what was cached after it.
- **Load**, at Engine construction before any request: the file is used only when its fingerprint
  (absolute artifact path, size and modification time, prefill signature, KV storage, speculative
  backend, RoPE scaling, the control vectors' digest, and the product binary's identity — build id plus executable size and
  time, so any rebuild invalidates it) and its Host geometry equal the running Engine's, and its
  size matches its tables. The file (format 5) holds the header, the block table, the snapshot
  table (each snapshot's anchor, tail, kind, the hits it still counted, and its branch-point and
  periodic flags, §9.3) and only then the
  slab bytes, so the loader chooses before it reads any slab. A Host tier
  that holds the whole file restores all of it. A smaller one restores whole snapshots, greedily
  by the GDSF density of §9.3 without its time-dependent base — (1 + hits) × the prefill a
  restore saves from the root, per additional byte of image, tail and anchor path. The loader
  recalculates the cost after each selection so that siblings share the cost of their common
  blocks. It reads only the slabs for those snapshots and their paths (`plan_host_restore`).
  The startup log then warns `prefix cache partly restored` with the kept and saved counts and the Host tier
  the file needs. A tier that holds none of the snapshots restores nothing, since a restore keeps
  only the blocks its snapshots resume through; the log then warns `prefix cache not restored`
  with the tier the file needs, and that the save at shutdown replaces the file. Entries are rebuilt Host-only, parents before children, without evicting
  anything, and their first requests restore blocks and images through the ordinary Host restore
  path. A damaged file loads nothing.
- The startup log shows the read of an accepted file as a progress phase (`loading prefix cache`,
  then `prefix cache read | bytes | time | rate`), then reports what was restored or why nothing
  was; the shutdown log reports the save.

---

## 6. Admission (lookup, choice, capacity)

### 6.1 Lookup

`PrefixCache::match(prompt)` runs on the worker:

1. Walk from the root. For block `b < floor(n/64)`, find the child by `block_hashes[b]`,
   then compare tokens and extra exactly. Stop at the first miss. This gives the matched path
   `N_0..N_{k-1}`, `k` full blocks.
2. Collect candidate snapshots: every snapshot anchored on the matched path (walk each node's
   list) whose tail tokens equal `prompt[64·(anchor.depth+1) .. F)`, with `F < n`. For
   ordinary generation, also accept `F = n` if a completed prefill saved the final hidden
   state. Wait for all restore streams before sampling from that state. MTP bridges from
   the final prompt position. Imported images and interior taps cannot certify this hit.
3. Frontiers inside a media item's token span are not valid resume points, and neither are
   frontiers past the item inside the block it begins in (`media_exclusion`). A block's key
   carries every item that begins before the block's end, while a snapshot's tail is compared as
   tokens alone and media tokens are placeholders: an item that begins in the frontier's own
   partial block would be in no key. Taps and endpoints are never placed there (a tap that would
   be moves to the item's first token), and match rejects such frontiers defensively, which also
   retires snapshots a file saved before this rule holds.

Complexity is O(k + snapshots on path). A 240 k prompt is 3,750 hash probes and exact 256 B
compares: tens of microseconds.

### 6.2 Choice

Compare every feasible snapshot on the matching path with replay. Replay starts
at the root or at a pinned graft. A graft excludes snapshots before its frontier.
For each candidate, estimate the time to finish the prompt.

```text
cost(s) = restore_seconds(s) + prefill_seconds(base=F_s, tokens=n-F_s)
restore_seconds = (landing_bytes + host_path_bytes + host_image_bytes + host_tail_bytes)
                  / measured_h2d_bw + per_batch_latency
```

`landing_bytes` is what other restores still copy ahead of `s` on the one restore stream: all of
them where `s` needs copies of its own, else up to the last one that copies a part of `s` (§6.3).

`prefill_seconds` is the existing calibrated machine model (`context_cost.cpp`: linear tokens
plus `B·S + S(S+1)/2` attention pairs, keyed by `prefill_signature`). Pick the minimum. Ties
favour replay, then fewer transferred bytes. The index counts unpinned resident
blocks as it visits the path. Each snapshot adds its own evictable tail.
Ranking takes one pass over the matches and uses the same page counts for each
pool. After a restore finishes, match and rank again with the current residency.

### 6.3 Capacity

```text
need_pages(s) = host_only_path_blocks(s)          // H2D destinations (shared once restored)
              + (s.tail_len>0 ? 1 : 0)            // private COW copy of the tail
              + growth_pages(prompt n, base F_s)  // existing entitlement: remaining prompt +
                                                  // bounded output window + per-lane cushion
need_state_slot = 1 active slot (a lane implies a free active slot)
```

The request is admissible with `s` iff `need_pages(s) ≤ available_pages`, where evictable pages
exclude pages pinned by this admission's own path. If replay does not fit, a
snapshot can still fit by sharing pages with another lane. If no candidate fits,
wait for resources.

- Root infeasible because active entitlements hold the pages: `TemporarilyBlocked`.
- Root infeasible even on an empty cache: `PermanentlyInfeasible`.

This is the same classification as today, computed by arithmetic.

**Backfill proof** (engine-architecture §5.2) uses the same arithmetic:
`need(borrower) + need(head root) ≤ free + all_evictable + Σ donor entitlements released`.
Hybrid mode does not issue it: a blocked FIFO head is never overtaken.

A proof with this arithmetic needs a growth reserve: without one, a borrower can take the pages a
long answer would grow into, and that answer then ends early (bounded completion, paged-kv §6.2).
With a 16K-token reserve per active sequence it was safe, but it moved latency instead of removing
it: queued short requests finished in 1.6 s instead of 35 s, while the long request already
decoding slowed by about their prefill time and the blocked long head started that much later. A
version worth adding has to bound the borrower's cost to the donor, keep the donor's decode rounds
running while a borrower prefills, or suspend a borrower to the Host tier when a donor needs its
pages (active-request preemption, a product change).

Every unpinned Device-resident cache entry (node or snapshot tail) owns its page bundle
exclusively, so evicting one returns exactly one page to each pool and the arithmetic is exact.
Exact-frontier tap tails are copied into their own pages for this reason (§7.4).

A candidate whose blocks or tail another restore is still copying is priced with those copies
(§6.2). Where it stays the best choice, the quote first looks for a lane that computes more of this
prompt (`hybrid_await_sibling`), whose next pass then does not wait for the copies, and otherwise
waits for the batches up to the last one it needs (`settle_restores`) and matches again. A request
behind the blocked head cannot be admitted, so where its quote would wait it reports
`TemporarilyBlocked` instead.

Neither a tap's tail copy nor the tail an admission pins while it copies it is part of any
entitlement. The derived output budget (`Engine::concurrent_output_budget`, the serving default
output limit) therefore leaves `max_new_taps + 1` pages of each pool free beside a lane's
entitlement. Without them, one lane over a pool no larger than its context reserves every page, and
a repeated prompt (an OCR page sent again, a regenerated answer) prefills from the root. A request
whose explicit limit fills the pool still runs, publishing no tailed tap and resuming from no tailed
snapshot.

### 6.4 Admit

Admission is the Engine's materialization transaction (`hybrid_reserve_materialization`, then
`progress_context_transaction` until `Published`). The first progress step stages it
(`hybrid_stage`), in the same Engine call as the quote:

1. Re-validate the quoted snapshot and path. Pin every path node up to `F_s` (removed from the
   device LRU) and pin `s`.
2. Evict from the device LRU until the pools hold every page the admission needs, then **reserve**
   them: `entitlement − F_s/64` for the fork, plus one per host-only path block and host-only tail.
   Reserve the lane's StateImage destination slot.
3. If anything is host-only, open a restore batch on the dedicated restore stream (ordered after
   the compute stream's queued work, since destinations may have been read by earlier kernels):
   - host-only blocks: materialize destination pages from the reservation, adopt them as cache
     references, mark the nodes `Filling`, and copy the slabs in runs of consecutive pages and
     slabs;
   - host-only tail: the same into a cache-owned page (the snapshot's tail is Device-resident
     again afterwards);
   - host-only image: copy the image slabs straight into the reserved destination slot.
   The batch is enqueued in the order a forward pass reads it (§6.5).

Activation (`hybrid_activate`) then builds the lane at once, without waiting for the copies: the
reservations return to the pools and the page-prefix fork takes them back; path pages are shared; a
partial tail is D2D-copied into a private page; the state is reset, D2D-copied from the snapshot's
device slot, or restored in place. The lane takes over the path pins and the snapshot pin is
dropped; a restore batch holds its own pins on the nodes and snapshot it copies until it lands.

Admission never evicts anything that another sequence has pinned. Evictions come from the device
LRU (§9.1) and complete synchronously: dropping a device copy is bookkeeping, since the data is
already backed up or deliberately discarded.

### 6.5 Restoring

A restore batch never holds its admission. `submit_restore` enqueues it on the restore stream in
the order a forward pass reads it, recording an event after each part:

1. the **prelude**: the snapshot tail bundle, every restored block's backend page, and the image's
   continuation hidden and DFlash local state;
2. then, for each model layer in forward order, that layer's state: a full-attention layer's KV
   planes of every restored block, or a linear-attention layer's conv and recurrent state.

`land_restore` makes the compute stream wait for the prelude (activation copies the tail and the
MTP bridge reads the backend pages and hidden) and hands the lane a ticket for the per-layer
events. The lane's first prefill pass waits for each layer's event just before that layer
(`TextContext::run_layers`), so it computes the early layers while later ones are still arriving;
with several GPUs the waits, and the fence before a restore or a Host write, cover every rank's
compute stream, because one stream copies every rank's share;
later passes are stream-ordered behind it. The chunk function itself looks the events up by
ticket (`PrefillContext::take_layer_ready`) just before its pass, because `poll()` retires a
landed batch and recycles its events, and program code between chunks polls: a batch already
retired has landed, so the pass has nothing to wait for. A lane released before its first pass makes the compute
stream wait for the whole batch, because the state slot it returns may still be a destination.

The index keeps the batch's nodes and tail `Filling`, and the batch keeps them and its snapshot
pinned, until `poll()` (every admission quote, and the block publication after each KV commit)
or `drain()` sees the last event. So no eviction,
dead-KV reclaim or Host write can free a slab or page a copy still reads or writes. Another
admission that would resume from them waits for the batch (§6.3).

Consequences:

- A Host revisit no longer waits for the host to notice the copy finished: under concurrency that
  was the rest of the other lane's decode round (~12 ms measured), and with an idle Engine a timer
  tick.
- The copy overlaps the restored request's own first prefill chunk: for a long context, the prefill
  of new tokens hides most of a multi-GB restore.
- Other lanes' decode rounds queue behind that prefill chunk as for any prefill. When the chunk is
  much shorter than the copy (a few new tokens after a very long restored context), they can wait up
  to the copy's remaining time once.

Failure: a CUDA error in a restore job is Engine-wide, as today. A request cancelled while staged
(before activation) waits for the restore stream, returns every destination and reservation, and
releases its pins.

### 6.6 Prefetching the blocked head

When the Device pool cannot hold every conversation, each admission restores most of its path
from the Host tier (the production agent log of 2026-09-26: 2.59 TB, a median 2.7 GB per turn).
For a short turn the first prefill pass waits for those copies, and other lanes' decode queues
behind it. The FIFO head usually waited seconds to minutes for a lane or for pages before that,
so its restore can happen during the wait instead.

- When the head stays blocked (hybrid mode does not backfill, §6.3), the Engine asks the Program to
  prefetch for it. The Program matches the prompt as a quote would, takes the source admission
  would choose, and copies up to 256 of its Host-only path blocks into Device pages. They are
  ordinary cached blocks: `Filling` until the batch lands, then unpinned at the MRU end of the
  device LRU. Admission later finds them Device-resident and restores only the rest.
- Pages come from the free pool and from host-backed cached blocks, least recently used first.
  The head's path is pinned meanwhile. A prefetch never drops a block's last copy, never waits for
  a transfer, and never runs beside an open admission or another prefetch. Active leases may evict
  the prefetched blocks like any cache.
- One batch is about 550 MB for 27B INT8 KV (about 20 ms of PCIe). The Engine retries for the same
  head only while the last attempt copied blocks or met a restore in flight, or the spare room
  grew, because matching walks the whole prompt path.
- A quote that would resume over a landing prefetch waits for it as for any restore (§6.3). The
  prefetch itself waits for nothing: while an admission's restore holds a part of the best source,
  it copies nothing and the Engine tries again.

In the production log about 57 % of the restored bytes could have been copied this way. The rest
did not fit beside the active sequences while the head waited.

---

## 7. Prefill, taps, decode, finish

### 7.1 Tap planning

`plan_taps(n, base F_s, hints, existing frontiers, media exclusions)` returns taps sorted by
position, each `{p, placement}` with `F_s < p ≤ n − 1`, `p` not strictly inside a media item's
exclusion (its token span, extended to the end of the block it begins in, §6.1; a candidate
inside one moves to the item's first token), and no existing or already-planned snapshot at or
near `p` on this path.

Candidates, in priority order:

| priority | source | placement | rationale |
|---|---|---|---|
| 1 | explicit markers (OpenAI breakpoints, Anthropic `cache_control`, C++ `PromptInput` markers) | exact | the client names reuse points |
| 2 | start of the final assistant generation opener | exact | the next turn re-renders the history after it (for example, stripped thinking) |
| 3 | end of tools, end of the leading System/Developer block | exact | compaction and new sessions sharing the preamble |
| 4 | `n − 1` ("prompt tail") | flexible | regenerate / retry of the same prompt |
| 5 | geometric ladder: for k = 0,1,…, `n − G·2^k` (G = `tap_ladder_tokens`), snapped back to a message boundary within the minimum gap | flexible | edits deep in history. Spacing grows with distance, so there are about log2(n/G) taps |

Each admitted reusable prompt can record one observed split. The bounded history
keeps only a position, a prefix fingerprint and a decaying vote. It has no reference
to any snapshot or page. The vote halves after 128 eligible admissions. A match for
planning alone cannot renew it. The next traversal can capture a state that was
too expensive or impossible to retain on the first pass. The restore path still
compares tokens and execution identity.

When all new prompt tokens stay in the private tail of a resumed block, a spare
tap can save the final state after sampling. A completed block could refer to a
copy from a different prefill schedule. Keep the newly computed tail and its
state together. This costs one state image and a private tail. It adds no chunk boundary. A repeat can then
use the entire prompt and sample again with the current request's settings.
Disposable prompts, branch reads and prompt scoring cannot create this tap.

With a host pool, a free device slot at admission and a spare tap, the planner
can add a checkpoint at a chunk end inside a long first gap. It keeps the other checkpoints in place. This costs
one more state image and shares the existing full blocks. If a peer waits for
a later point during prefill, the planner drops the optional point before it
issues the copy. If an edit precedes a short
last message and the split does not pay, the start of that message can take the
place of the nearby opener. The number of available taps does not change.
If another request needs that prefix during prefill, a tap in the final partial
block cannot serve it yet. The waiting request can move a nearby automatic
tap to the last complete block. Explicit boundaries stay in place.


- **Exact** taps snapshot the state at `p` itself. The prefill pass takes up to four of them
  inside a chunk (§7.2); elsewhere a tap splits the chunk at `p` (one more forward pass). Semantic
  boundaries are where later prompts diverge, so the exact position is worth it.
- **Flexible** taps never split: the snapshot is taken at the end of the chunk that reaches `p`, or
  at the start of the prompt's final chunk when `p` lies in it (the prompt tail always does). A
  chunk boundary costs nothing beyond the snapshot copy.
- Semantic boundaries (generation opener, structural) closer than 64 tokens form one cluster and
  only its earliest position is kept: a short user turn puts the system-block end next to the
  opener, and a snapshot at the system-block end serves new conversations sharing it while the
  next turn recomputes fewer than 64 tokens.
- A snapshot serves every prompt that diverges after it, so proximity only makes a *later*
  candidate redundant: a non-explicit candidate is dropped when an accepted tap, an existing
  snapshot on the path or the base lies at most 64 tokens before it. Ladder candidates keep
  `tap_min_gap` (default `max(1024, chunk)`) on both sides instead. The opener therefore absorbs
  the prompt tail in chat traffic, leaving one exact tap per request.
- Only markers with explicit evidence (a client-named breakpoint) are priority 1. Protocol-automatic
  markers (OpenAI default caching, Anthropic automatic `cache_control`) are planned as structural
  boundaries, but they mark the conversation's latest turn rather than a prefix conversations
  share.
- Explicit and structural taps (not protocol-automatic ones) are published as `Boundary`
  snapshots: conversations may share them, so a lineage moving past one supersedes it only while
  no other conversation has continued from it (§9.3). A cluster keeps this from any member it
  drops.
- A request that resumed from an endpoint snapshot proves its client echoes generated turns token
  for token (agent loops, preserved reasoning), so its own endpoint serves the next turn and the
  generation opener is not tapped. Measured on a tool-calling agent trace (27B NVFP4, INT8 KV,
  `--preserve-thinking`), the opener split cost about 15 ms of a ~70–130 ms turn TTFT. Requests
  that resumed from a tap keep the exact opener: their client re-renders history.
- A `Disposable` request (a decision read) keeps no tap past its last explicit marker: no request
  continues it, so a snapshot of its own text (the question) serves nobody and an exact tap there
  only costs a pass.
- On an Engine with a drafter (`--spec`), a request without drafting
  (`ExecutionOptions::speculative_drafting = false`, one output token; rerank judgements and the
  decision reads of one-character labels) keeps only exact taps, and the drafter's prompt work
  (the MTP bridge and KV, the DFlash context) runs only below the deepest one or its resume point:
  the snapshots it publishes there carry the drafter's state for drafting requests, and the rest
  of its prompt runs without the drafter. It publishes no endpoint, since its drafter state stops
  short of it (`Engine::read_endpoints_need_drafting`). The first decision read of a label of
  several digits drafts, so the reads of its next digits resume from its endpoint; Flash-Next,
  whose reads without drafting publish entries that serve only such reads, and the other families
  run it without drafting.
- Hints are the Frontend's existing `message_boundaries` plus the structural boundaries it already
  computes.
- At most `max_new_taps` (default 8 with a Host tier, 2 without) taps are kept per request.

Tap placement is a function of the prompt, so it is deterministic. Endpoint snapshots are exact
(§7.7).

An exact tap can split prefill if the pass cannot take it. The chat template's rewrite
frontiers do not require extra passes.

### 7.2 In-pass exact taps

A prefill chunk can save up to four exact checkpoints inside the pass
(`TextContext::set_gdn_taps`). Text, image and video requests use the same path.
Before reserving a slot, the scheduler applies the media encoder's limit of one
item per pass. If a second item would enter the chunk, the chunk ends before
that item, at a whole piece boundary where possible. Checkpoints inside an
excluded media span remain ineligible.

When the generation opener and the end of a media prompt share a private
page, the cache can also save the final state and hidden vector. This uses
one more checkpoint within the tap limit. A retry can sample directly from
that state. It avoids running the opener again in a separate pass. The
earlier checkpoint still serves a turn with a different opener.

- Before the chunk, each tap reserves a staging snapshot slot (as a chunk-boundary tap does, §7.4);
  a tap without a free slot, inside an exclusion or at most at the lane's last capture ends the
  chunk at it instead.
- Every GDN layer runs its causal convolution and its gated delta rule once per piece: from the
  lane's source slot to the first tap's slot, from each tap's slot to the next, and from the last
  tap's slot to the destination. Each call starts its chunk grid at the piece's first column, as
  the pass split at the tap would, so the tapped convolution history and recurrent state equal
  that pass's. The attention layers, the MLPs and the KV writes run over the whole chunk.
- The final norm's column `p − 1` is copied into the slot's continuation hidden.
- After the chunk, the program publishes the pending taps (§7.4). It releases
  unused reservations if the executor stops early.

Tensor parallelism divides GDN heads across ranks. A masked drafter needs its
context ring to end at the checkpoint. Both paths still split the chunk at an
exact tap. MTP uses the bridge from the resumed frontier.

### 7.4 Tap publication

At the chunk boundary the tap takes a staging device snapshot slot, copies the lane's committed
StateImage into it (including the continuation hidden of column `p − 1`, which prefill keeps while
taps remain) and waits as a **pending tap** of the lane. It is published as soon as the blocks it
anchors on are committed tree nodes:

- the anchor `p/64 − 1`, which for an MTP backend (one token behind the text frontier) commits
  only after the next chunk even when `p` is page-aligned;
- for `p % 64 ≠ 0`, block `p/64` as well, whose first `p % 64` columns are copied into a
  cache-owned tail page, so every cache entry keeps an exclusive page (§6.3).

Publication creates a `Snapshot{Tap}` with `device_slot` = the staging slot and enqueues D2H
write-through of the image (and tail) into host slabs; `live_snapshots_below++` along the path.
Once write-through completes, the slot becomes an **evictable device snapshot** (§9.2). A finishing
lane publishes its remaining pending taps from its own last page, or drops them.

### 7.5 Recomputed region

When `F_s < 64k`, blocks `[F_s/64 .. k)` already exist in the tree but are recomputed, because the
recurrent state must be rebuilt. The sequence writes them into its own private pages. At block
commit (§7.6), each such block finds the existing node, so the private page stays private
(`Duplicate`) and is freed at finish. The tree is not modified. KV-write elision, which maps the
existing pages and discards those writes, is an optional optimisation (§12.4).

### 7.6 Block commit (prefill and decode)

After any commit that advances every enabled pool's committed frontier across a block end
`64(b+1)`:

- If `child(N_{b−1}, key(b))` exists with a Device copy: the sequence's page stays private
  (`Duplicate`). If it exists host-only, it adopts the sequence's page as its Device copy. Otherwise
  **insert** a node owning the sequence's page. The node stays pinned for this sequence.
- D2H write-through of the lane's Device-only nodes is enqueued in one batch when the lane releases
  its path (finish, abort or cancel), before the nodes become evictable. Batching coalesces runs of
  consecutive pages and slabs into one strided copy per plane, and pinned nodes need no backup yet.

The block-table row is unchanged, so no GPU work is needed.

Only committed tokens count. Speculative provisional lead, rejected columns and MTP/DFlash lag are
excluded by requiring every enabled pool's *committed* frontier (paged-kv §9.1).

Decode blocks become cacheable the moment they fill. A later request that shares a long generated
output, such as an agent re-sending the assistant turn, can resume from the endpoint snapshot
(§7.7).

### 7.7 Finish and cancel

At terminal settlement (Finish, or Cancel after at least one committed unit):

1. If the request is cache-enabled, every pool has committed the frontier (the backend up to its
   own frontier, `F_end − 1` for MTP) and `F_end − (deepest snapshot on path) ≥ 64`:
   - The active StateImage itself becomes the snapshot image (frozen, no copy) in a device snapshot
     slot; if none is free, one is evicted (§9.2), otherwise the endpoint is skipped.
   - The partial last page (`F_end % 64 ≠ 0`) moves to the snapshot as its tail. There is no COW,
     because the writer is terminating. The backend page keeps its own committed extent.
   - Publish `Snapshot{Endpoint}` and enqueue D2H write-through of the image and tail.
2. For every pinned node: `active_refs--`. A node that reaches 0 goes to the device LRU tail
   (§9.1), inserted in **reverse block order**, so deeper blocks are evicted before shallower
   ones.
3. Free `Duplicate` and growth pages. Release the active state slot.

**A turn that a stop string ends.** The visible text ends where the stop string's match began,
and a state that has read tokens of the match continues no later prompt. The output session
reports the round in which a match prefix is first held back and the number of the round's tokens
before it (`OutputDecision::stop_hold_after`), and whether a finish cuts the output there
(`stop_cut`; a stop string that stays in the output ends inside the round's last token and cuts
nothing the state has read).

- The match begins in the round that ends the turn: the Engine commits only the round's tokens
  before it (`CommitDecision::accepted_tokens`), so `F_end` is that position and step 1 publishes
  the endpoint as for any turn, with every speculative backend and without the hybrid cache too.
- The match begins in an earlier round: the lane keeps the state after exactly the tokens before it
  in a device snapshot slot of its own (`HybridLaneState::hold`), replaced when a later match
  begins. A round without drafts (or the prompt's last step) has not read the token that begins the
  match, so the lane's StateImage is copied. An MTP round folds the row's replay records once more,
  with that many columns and the kept image as destination, before the fold that commits the
  round, and copies the target's hidden at that column: the same state transition a round ending
  there commits. At Finish the kept state is published as the turn's `Snapshot{Endpoint}` at its
  frontier (its tail copied from the lane's page, as a tap's), under the conditions of step 1.
  The state at `F_end` is not published. Any other finish drops the kept state.
- A DFlash or DFlash2 round keeps the same folded image and hidden. Its image also carries the
  drafter's local context, which ends at the round's base until the next round appends the
  round's target features: the kept image takes a copy of the lane's context and the features of
  the tokens before the match (`enqueue_dflash_context_append` with the kept image as
  destination), through the pinned ingress that a terminal row's append uses, so the host waits
  for it. A row whose image is a pending fork keeps nothing. A round without drafts keeps its
  image only when the context already ends at the frontier (after a prompt).
- With zero snapshot slots the tree can use the separate stop reserve below.
  At Finish it copies the held state to the retiring lane and keeps the existing KV page
  up to the matching position. It does not shorten a shared page or publish the hidden
  text after that position. The reserve is limited to eight images, even with more lanes.

`Disabled` requests (Serve warmup, `--no-prefix-reuse`) never insert nodes or snapshots.
Their pages are freed at terminal.

---
