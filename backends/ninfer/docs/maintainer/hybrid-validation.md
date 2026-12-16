# Hybrid cache qualification

Check tuning assumptions, optional features, tests and risks.

[Return to Hybrid prefix cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html)

## 11. RTX 5090 / sm_120a optimisation requirements

### 11.1 Streams

- Restores run on a dedicated non-blocking restore stream, ordered after the compute stream's
  queued work (destinations may have been read by earlier kernels), with an event after the
  prelude and after each layer (§6.5).
- Write-through runs on the Program's transfer stream. Every write shares that stream and every
  restore the restore stream, so each list completes in order.
- Stream priorities are not set. The design gave restores the highest and write-through the
  lowest priority; measurement has not shown the need.

### 11.2 KV page transfer

Device plane order is unchanged: one page is `planes` contiguous slices, 64 planes for 27B INT8
plus MTP. The Host slab layout packs a block's Main page with its Host page layout and the backend
page at the next 4 KiB boundary, so a transfer is a pure copy with no requantisation, and restore is
bit-exact for every KV profile.

Implemented: the copy engines. Runs of consecutive device pages whose slab records advance by one
constant pitch (within one pinned chunk and the device's maximum copy pitch) move as one
`cudaMemcpy2DAsync` per plane; a restore orders the planes by model layer.

Not implemented, kept as options if restore bandwidth or SM interference ever matters: an SM copy
kernel reading pinned slabs through mapped pointers (16 B vector accesses, a capped grid so other
lanes' decode keeps its SMs, layer-major work items), and `cudaMemcpyBatchAsync` over coalesced
runs. The design's acceptance bar was ≥ 85 % of the contiguous `cudaMemcpyAsync` peak for 2 MiB
copies in each direction; the copy-engine path reaches 24–27 GB/s on the measuring machine's
PCIe 5.0 x8 link.

### 11.3 Other rules

- A snapshot image copy is a set of Device copies over the image's parts (48 SSM + 48 conv +
  hidden + ring), about 0.25 ms for a 27B DFlash2 image.
- CUDA Graph keys, decode graphs and block-table publication are unchanged. Prefill is not
  graphed.
- All cache bookkeeping is host-side O(1) or O(path). Index arenas are reserved at startup from
  `M`, `D` and `host_cache_bytes`.

### 11.4 Cost coefficients

Admission choice (§6.2) and Host valuation (§9.3) use the Engine's context-cost model: prefill
chunk, token and attention-pair coefficients measured for the artifact's prefill signature, and the
Host-to-Device transfer coefficients of the RTX 5090 class (a local preset can replace them).
Uncalibrated terms keep the index's generic defaults. No separate calibration runs at startup.

---

## 12. Optional features (each gated by its own measurement)

1. **Layer-pipelined restore** (implemented, §6.5). The first prefill pass's layer `l` waits on
   the restore's event for layer `l` (`cudaStreamWaitEvent`), so the restore overlaps compute; the
   admission itself never waits for the copies.
   - Gate: TTFT reduction ≥ 30 ms p50 on host-restore requests of ≥ 50 k tokens.
2. **In-flight prefix coalescing** (implemented, `hybrid_await_sibling`). An admissible FIFO head
   whose prompt shares more tokens with a lane still prefilling than the cache can serve now
   reports `TemporarilyBlocked`, holding no pins, until that lane's snapshot at the divergence
   publishes; it is then admitted from it.
   - Target: the block boundary `⌊d/64⌋·64` below the divergence point `d` (at most `n-1`),
     added to the sibling's remaining plan as an exact tap. A frontier inside a block would
     publish only once the sibling completes that block. The sibling's deepest planned exact tap
     at or below `d` serves instead when it is at least that deep, or when prefilling the tokens
     between them costs no more than one chunk's fixed cost.
   - A snapshot the sibling has captured in the shared prefix but not yet published (its block or
     MTP backend page is incomplete) is also waited for. It publishes within the sibling's next
     chunk.
   - It waits only when the prefill it saves exceeds the split it may add, and when twice the
     sibling's predicted prefill up to the target (other lanes' decode rounds interleave) is within
     half the Engine's queue timeout (`pending_timeout_ms`). The saving is its prefill from its
     own resume point less its prefill from the target: the pass it runs either way is not saved.
     Counting it as saved once made questions that share their first token after a cached state
     wait one token deeper and split the sibling's pass for it. A waiting head stays in the FIFO.
   - Vision prompts do not coalesce: placeholder tokens are equal for different media.
   - Every sibling prefill boundary re-arms admission, and the head stops waiting once the sibling
     passes the target, finishes or is cancelled. So a missing snapshot never blocks it for long.
   - Gate: total prefill tokens reduced on the concurrent-shared-prefix trace, with no TTFT
     regression for other requests.
3. **Output-boundary snapshots** (not implemented). The Frontend's output parser signals structural boundaries
   (after `</think>`, before `<tool_call>`), and the Program snapshots the state at that exact
   committed frontier.
   - Without speculation: D2D of the active slot at the round boundary.
   - With speculation: a two-segment ReplaySSM Fold, `S0 → slot` over the first `j` records, then
     `slot → active` over the rest. This is bit-identical by the Fold contract. Conv and ring taps
     are split as in §7.2.
   - Gate: reuse gain on thinking-stripped agent traces.
4. **KV-write elision** (not implemented) for the recomputed region (§7.5): map existing pages and send those KV
   writes to a scratch page.
   - Gate: measurable page savings under pressure.

---

## 13. Test specification

The test design follows. §13.1 and §13.3 are implemented (`ninfer_prefix_cache_index_test`,
`ninfer_qwen3_5_hybrid_prefix_real_test`, see Status); §13.2 applies to the unimplemented Ops.

### 13.1 Host-only unit tests (`tests/test_prefix_cache_index.cpp`)

- **BlockTree**
  - insert/match with exact tokens and extra keys;
  - a forced constant `lookup_hash` must not produce a false hit;
  - different media digest with the same tokens must miss;
  - tail snapshot matches on exact tail tokens only;
  - `F ≤ n − 1` is enforced;
  - duplicate snapshot publication is a no-op.
- **Liveness**
  - `live_snapshots_below` stays correct under interleaved publish, evict and subtree deletion;
  - losing the last copy deletes exactly the subtree's snapshots.
- **Device LRU**
  - tail-first order after release;
  - a snapshot's tail stays on the Device while the snapshot holds a slot, and becomes evictable
    when it gives the slot up;
  - hits move the whole path to MRU;
  - backed entries are consumed before unbacked;
  - pinned entries are never returned.
- **Host GDSF**
  - hand-computed cases: two siblings, nested ancestor/descendant, frequency;
  - dead KV is reclaimed before any snapshot;
  - the victim's exclusive path is freed;
  - `L` is monotonic.
- **Supersession and admission**
  - a lineage's previous snapshot is superseded, and a hit retains it again;
  - a hit on a tap that only its prompt's next tap superseded makes it a branch point, and
    questions about one document keep resuming from the first request's ladder tap through a Host
    tier its blocks overflow;
  - the first question about a document whose taps pass one Device slot along keeps its newest
    superseded tap through its block write-through and its later image writes, and the next
    question resumes from it;
  - a lane's block write-through displaces no retained snapshot worth more than the lane's most
    valuable retained one, and none when the lane published none;
  - hits count until a third of the block capacity has been published since the last hit, a
    periodic snapshot's half of them for another third (a branch point or not, and none for one hit
    in a burst), and a hit adds to the hits still counted;
  - a superseded snapshot passes the hits it counted to its lineage's next snapshots and their
    claims, and an endpoint supersedes only an endpoint;
  - a `Boundary` snapshot is superseded only while no other conversation continued below it;
  - Device slots go to superseded owners, then to the least valuable Device-only owner for a new
    snapshot worth as much, then to the least recently hit Host-backed owner;
  - a Host image write displaces only snapshots worth no more than the new one.
- **HostSlabPool**
  - exhaustion, reuse and chunked allocation;
  - a slab never crosses chunks.
- **TapPlanner** (property tests over random prompts and boundaries)
  - all taps 64-aligned, in `(F_s, n−1]`, outside media exclusions;
  - deduplicated against the path;
  - priority order and budget respected;
  - the ladder stays within about log2(n/G) + 1 taps;
  - deterministic.
- **Admission arithmetic**
  - candidate fallback order;
  - Blocked vs Infeasible classification;
  - backfill proof on constructed states;
  - quote staleness via `cache_epoch`.

### 13.2 Op qualification (op-development.md contract, real 27B and 35B-A3B shapes)

- **In-pass taps** call the qualified convolution and GDN Ops once per piece with their state
  slots, so they need no Op of their own; the real-artifact restores (§13.3) resume from them.
- **`paged_kv_transfer`**
  - exact bytes for BF16, INT8, FP8, NVFP4 and K8V4, with Main+MTP and Main+DraftFull bundles,
    random page IDs, both directions;
  - bandwidth ≥ 85 % of the contiguous peak;
  - a concurrent-decode interference measurement is recorded.

### 13.3 Real-artifact integration (the design's scenario set)

Each scenario runs for `--kv-dtype` in {bf16, int8, fp8, nvfp4, k8v4} × backend in {none, mtp,
dflash2}. Scenarios marked "full matrix" run for every combination; the rest use int8 × {none,
dflash2}.

| scenario | assertion |
|---|---|
| resume-equivalence (full matrix) | resumed vs root: first-token logits within tolerance; greedy top-1 agreement over 256 tokens ≥ the chunk-decomposition baseline (root with a different `--prefill-chunk`); CausalScoring NLL difference within the same baseline |
| multi-turn exact endpoint | turn k+1 reuses `F_end(k)` exactly, and the tail was COW'd |
| re-rendered history (thinking stripped) | reuse ≥ `floor64(n_k − 1)` |
| edit deep message | reuse = the deepest ladder tap below the edit |
| shared preamble across 8 sessions | device pages for the preamble counted once; all 8 hit |
| concurrency 8, identical prompts arriving together | correct outputs; no double restore of a Filling node |
| host-only restore (D snapshot slots evicted) | same outputs as device resume; `Restoring` observed |
| cancellation mid-prefill | taps and completed blocks published; next identical request reuses them |
| Vision: same image vs different image, identical tokens | hit vs miss; no resume inside a span |
| pressure with active growth | active request extends by evicting cache; bounded completion unchanged |
| one lane, pool = context, derived budget | the repeat of a prompt resumes at its generation opener (§6.3) |
| host cache 0 | device-only cache works; unbacked eviction deletes subtrees correctly |
| `Disabled` request | tree and snapshot counts unchanged |
| protocol usage | `cached_tokens` / `cache_read_input_tokens` equal `reuse_tokens`; streaming `message_start` exact |

Fault injection covers:

- a failed host allocation at startup, which is a clear startup error;
- a forced CUDA error in a transfer job, which gives Engine-wide failure and cleanup with no leaked
  pins (checked by `prefix_cache_stats` after restart);
- `compute-sanitizer --tool memcheck` on one concurrency-8 scenario, for the lifetime claims.


---

## 14. Legacy code and configuration

### 14.1 Code that Hybrid mode bypasses (retained for Legacy mode)

This list records what Hybrid mode does not use. It is deleted only if Legacy mode is later
retired by an explicit decision.

- `src/runtime/engine/context_cache/`: `resource_manager.h`, `materialization_planner.h`,
  `shared_capture_planner.h`, `resource_search.h`, `context_portfolio_value.h`,
  `materialization_budget.h`, `seal_window_claim.h`. `context_cost.*` is reduced to the machine
  model.
- `src/models/qwen3_5/program/planning/`: `pressure.cpp`, `pressure_planner.{h,cpp}`,
  `checkpoint_recovery.cpp`, `resource_projection.h`, `rebuild_work.h`. `request_plan.cpp` is
  reduced to base planning.
- `src/models/qwen3_5/program/transactions/`: `materialization.cpp`, `capture.cpp`, `commit.cpp`.
- `src/models/qwen3_5/program/storage/`: `kv_store.h` (logical pages, address spaces) and
  `host_kv_store.h` are replaced. `state_store.h` is reduced to active and snapshot slots.
  `context.cpp` is rewritten.
- `src/core/host_kv_arena.*` and `src/models/qwen3_5/program/prefix_identity.*`.
- `src/runtime/contract/resources.h`: the pressure, target, candidate, checkpoint-ref and
  revision types.
- Options: Legacy-only `device_state_slots`, `host_state_slots`, `host_kv_capacity_bytes`,
  `max_private_continuations`, `max_shared_prefixes`, `max_long_anchors_per_continuation`,
  `long_anchor_min_spacing_tokens` and their CLI flags are rejected in Hybrid mode.
- Tests asserting owner, catalog or pressure-target behaviour keep running in Legacy mode.

### 14.2 Configuration surface

```cpp
enum class ContextCacheMode : std::uint8_t { Legacy, Hybrid };

struct HybridPrefixCacheOptions {                           // used only when mode == Hybrid
    std::optional<std::uint32_t> device_snapshot_slots;     // --device-snapshot-slots
    bool fit_device_snapshot_slots = false;                 // set when the count is a default
    std::optional<std::uint32_t> max_new_taps;              // --cache-taps-per-request
    std::optional<std::uint32_t> tap_ladder_tokens;         // --cache-tap-ladder (G)
    std::optional<std::uint32_t> tap_min_gap_tokens;        // --cache-tap-min-gap
    std::filesystem::path persistent_file;                  // --prefix-cache-file (§5.5)
    std::string persistent_identity;                        // set by the product binary
    PrefixCacheSaveControl persistent_save;                 // abandons the save (§5.5)
};

struct ContextCacheOptions {                  // existing struct, extended
    ContextCacheMode mode = ContextCacheMode::Legacy; // the Engine's default; ninfer-serve selects Hybrid
    HybridPrefixCacheOptions hybrid;
    // Hybrid mode: host_cache_budget_bytes (--host-cache-mib) sizes the one slab pool.
    // ... existing Legacy fields unchanged ...
};
```

Engine construction (`normalize_engine_options`) resolves every unset Hybrid value, and
`Engine::options()` reports the effective ones. With `C = max_concurrency`, `chunk =
prefill_chunk` and a Host tier present when the budget is nonzero:

| value | default | reason |
|---|---|---|
| `host_cache_budget_bytes` | 8 GiB (`kDefaultHybridHostCacheBytes`); 0 disables the Host tier | the Legacy Host KV default |
| `device_snapshot_slots` | `C + 2` | one resident snapshot per live conversation, one staging slot, and one for a shared prefix or another conversation, which a small Host tier cannot hold (§5.4) |
| `max_new_taps` | 8 with a Host tier, 2 without | without Host, taps would evict other conversations' snapshots |
| `tap_ladder_tokens` | `max(4096, 2·chunk)` | ladder taps land on chunk boundaries; a finer ladder only duplicates them |
| `tap_min_gap_tokens` | `max(1024, chunk)` | the same |
| KV capacity (`ninfer-serve`) | `--kv-capacity auto` unless given | free VRAM becomes Device block cache |

Legacy capacity options (`device_state_slots`, catalogs, anchors) are rejected, and the Legacy
Host pools (`host_state_slots`, `host_kv_capacity_bytes`) are zero in Hybrid mode.

---

## 15. Risks and mitigations

| risk | mitigation |
|---|---|
| Exact taps cost one prefill split each | Only semantic boundaries are exact (explicit, generation opener, structural); the prompt tail and ladder are flexible and cost no split. The proximity rule leaves one exact tap per chat request, and none after an endpoint resume. The pass takes exact taps inside a text chunk (§7.2); vision chunks, tensor parallelism and DFlash/DFlash2 still split at them. |
| Snapshots crowd KV out of host memory | GDSF weighs bytes against recompute seconds on the same scale for both. Dead-KV sweep runs first. |
| Write-through competes with decode | Copy engines only, batched when a lane releases its blocks; decode rounds/s were unchanged with prefetch and write-through active. Write-through can be throttled when decode is active without changing correctness. |
| Unbacked device eviction deletes subtrees | Only happens with no or full host cache. Backed entries are always preferred. |
| Large pinned allocations on Windows | Chunked allocation; the startup ledger reports the resolved size. |
| Hybrid mode ignores session keys | Content addressing reproduces chain reuse; the protocol surface is unchanged in both modes. |
