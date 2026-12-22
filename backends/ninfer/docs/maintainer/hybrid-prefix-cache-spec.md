# Hybrid prefix cache

The hybrid prefix cache (HPC) is the default prefix-cache mode of `ninfer-serve`
(`ContextCacheOptions::mode = ContextCacheMode::Hybrid`; `--use-alt-prefix-caching` names it). It
reuses prompt prefixes through content-addressed 64-token KV blocks and sparse recurrent-state
snapshots, kept on the Device and in one pinned Host tier. The checkpoint catalog
([Resource scheduling and context cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html),
`ContextCacheMode::Legacy`) is the Engine's default and serves what the hybrid cache does not;
`--use-original-prefix-caching` selects it in the server. The two modes coexist. Ian Ranson designed and built the
mode in [Wallawalla47/ninfer-custom](https://github.com/Wallawalla47/ninfer-custom).

| Reference | Use this page to |
|---|---|
| [Hybrid cache admission](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-admission.html) | Trace cache records, prefix lookup, taps and state capture. |
| [Hybrid cache eviction](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-eviction.html) | Inspect the Engine interface and the eviction algorithm. |
| [Hybrid cache qualification](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-validation.html) | Check tuning assumptions, optional features, tests and risks. |

The [server options](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#server-options) specify the current limits.
The original qualification used one RTX 5090 (`sm_120a`), Qwen3.5 dense and MoE models, one to eight requests,
BF16, INT8-G64, FP8-E4M3FN-row256, NVFP4-G16 and K8V4 caches, with no draft, MTP, DFlash or DFlash2.

The mode also runs over pipeline stages and tensor parallelism (`--devices` with more than one
entry), where `ninfer-serve` selects it only when `--use-alt-prefix-caching` is named. Its state
images are sharded over the ranks like the live state, and its copies run on every rank's stream.
The checkpoint catalog's own policies are rejected with it (`--auto-long-anchors`,
`--auto-prefix-grid`, `--context-cache-policy`, `--release-diverged-checkpoints`,
`--thorough-admission-search`, `--recency-eviction`, `--value-aware-demote`, the disk tier). Host
restores and snapshot copies take the rank-stream form of the KV and StateImage copy routines, and a
Vision prefill uses the concurrent overlay window when one is configured. The measurements below are the original
author's on an RTX 5090.

Coexistence rules:

- The mode is fixed at Engine construction. `ninfer-serve` selects Hybrid unless
  `--use-original-prefix-caching` is given or an option only the catalog serves selects the
  catalog: its capacities (`--device-state-slots`, `--host-state-slots`, `--host-kv-mib`,
  `--max-private-continuations`, `--max-shared-prefixes`, `--max-long-anchors-per-continuation`),
  anchors and policies, the disk tier, slot files, several `--devices`, `--no-prefix-reuse` or a
  `--graft`. With `--use-alt-prefix-caching` named, several `--devices` keep Hybrid and the other
  options are rejected instead; Hybrid-only
  options are rejected with the catalog. `--host-cache-mib` applies to both modes (in Hybrid mode
  it sizes the Host slab pool). Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and
  Qwen3.8-Flash-Next run context caches of their own, and their Engine reports the Legacy mode.
- Hybrid mode reuses the active-execution machinery unchanged: `LogicalKVPageStore`,
  `KVAddressSpaceStore`, execution rows, the active `StateStore` images, prefill/decode/speculative
  paths. It replaces only admission-source selection, retention, capture and pressure. Tree nodes
  hold non-writer references to logical pages; active address spaces map those pages exactly as a
  Legacy shared-prefix fork does.
- Nothing in §14.1 is deleted while Legacy remains a supported mode.

---

## 0. Summary

| | Legacy mode | Hybrid mode |
|---|---|---|
| Unit of reuse | owner/checkpoint (private continuation, shared prefix, 5 checkpoint kinds) | content-addressed 64-token KV block + sparse state snapshot |
| Identity | per-owner token ledgers, session index, shortlist keys, markers | exact token path in one radix tree (hash only for lookup) |
| KV sharing across sessions | only through an optional shared-prefix publication that must beat a private baseline | unconditional: identical blocks are one physical page |
| State checkpoint capture | prefill chunk split at the frontier + copy | a copy of the committed state at a chunk boundary; only exact taps (client breakpoints, generation opener, structural boundaries) split a chunk (§7.1) |
| Admission | bounded heuristic search over complete targets; up to 250 ms planning allowance per admission boundary | O(prompt blocks) lookup + arithmetic capacity check, no search |
| Pressure | monotone degradation graph, joint post-state projection, ordered stage peaks, one global transaction | independent eviction per tier: device LRU and host GDSF (GreedyDual-Size-Frequency) |
| Host tier | variable-extent arena with allocator geometry and a separate StateImage slot count | one pinned slab pool; KV blocks and snapshots share it with no fixed split between them |
| Device ↔ host | demote on pressure (copy before release) | asynchronous write-through when a lane releases its blocks; device eviction never copies |
| Code | ≈25 k lines in `runtime/engine/context_cache`, `program/{planning,transactions,storage}`, host arena, resource contracts | ≈6.1 k lines in `runtime/prefix_cache`, `program/prefix` and the Engine's `HybridResourceManager`, plus ≈1.8 k lines of integration |

What the design changes for users:

- **More reuse.** Every committed full block of every request becomes reusable, including
  cancelled and partially prefilled requests. Snapshots are deduplicated by content, so one
  snapshot serves every session that shares its prefix. Tap density is limited only by host memory,
  not by per-continuation anchor counts or catalog slots.
- **Lower TTFT.** No planning search. Host restores never hold an admission: they overlap the
  restored request's first prefill pass layer by layer while other lanes keep decoding (§6.5).
  Only exact taps split a prefill chunk, and the template's rewrite frontiers no longer do.
- **Throughput unchanged.** Kernels, page layout, block tables and CUDA Graph keys are unchanged.
  A flexible tap costs one Device copy of the state image (about 0.25 ms) at a chunk boundary.
  Cold prefill and decode match Legacy at the same pool size (on an RTX 5090: 10.2k against 10.1k
  tok/s prefill, 84.6 against 84.9 tok/s decode).
- **Better memory efficiency.** Shared prefixes are stored once. KV that no snapshot can reach
  ("dead KV") is reclaimed first. The host pool has no fragmentation and no split between KV and
  state.

---

## 1. Why a second design

Evidence is taken from the Legacy sources and documents.

1. **Ownership instead of content.** Reuse depends on which *owner* holds a checkpoint: private
   continuation, shared prefix, SessionIndex binding, or one of five checkpoint kinds
   (`SessionEndpoint`, `TurnClosure`, `ResponseReplay`, `LongAnchor`, `SharedStablePrefix`). It is
   also bounded by catalog slots (`max_private_continuations`, `max_shared_prefixes`,
   `max_long_anchors_per_continuation`). Two sessions with the same 30 k-token system+tools prefix
   share KV only if a shared prefix was published. Publication must be *strictly better than the
   private-only baseline* (resource-scheduling §7.2, §8.3).
2. **Planning cost on the critical path.** Materialization runs a bounded heuristic search over
   complete pressure targets. The Program projects joint post-states, stage peaks and Host
   allocator geometry for each target (§7.3–§8.7). Every admission boundary has a 250 ms
   planning allowance. That time sits directly in TTFT for the head request and
   stalls the worker for everyone else.
3. **Split chunks.** A checkpoint at an arbitrary frontier splits a prefill chunk (`text.cpp`
   `prefill_split_frontier_`), producing a short, inefficient chunk. `rewrite_execution_frontiers`
   adds more splits so replay matches the original decomposition.
4. **Host fragmentation and partitioning.** Host KV is a variable-extent arena whose feasibility
   depends on extent geometry, not free bytes (paged-kv §5.3). Host StateImages are a separate
   slot count. `--host-cache-mib` resolves a *static* split between them at startup.
5. **Fragility.** Correctness depends on invariants spread across the ResourceManager and Program
   boundary: capability generations, resource revisions, owner edges, claims, seal windows,
   borrowed-read ownership, and absolute ResourceResult adoption. Recent fix history
   (planning races, shared catalog saturation, lease reclaim) shows the maintenance cost.
6. **Size.** About 25 k lines: `context_cache/` 7.0 k, `planning/` pressure/recovery/request 6.6 k,
   `transactions/` 4.5 k, `storage/` 5.2 k, Host arena + prefix identity + resource contracts
   1.8 k.

The fundamental constraint does not change. Qwen3.5 is hybrid: 48/64 (27B) or 30/40 (35B-A3B)
layers are Gated DeltaNet with a recurrent state that cannot be rolled back. A prefix is therefore
reusable only at a position where the complete recurrent state exists. HPC keeps that rule and
builds everything else around making such states **cheap to create, cheap to store, and exactly
addressable**.

---

## 2. Prior art used

| Source | Idea adopted |
|---|---|
| vLLM automatic prefix caching | Full blocks keyed by (parent, tokens, extra keys). Reference-counted. Freed blocks go to an LRU queue in reverse order, so tail blocks are evicted first. Evictable blocks count as free capacity. |
| vLLM hybrid/Mamba prefix caching | Recurrent state is cached only at block-aligned positions. A hit is the deepest aligned position that has state. |
| SGLang RadixAttention / MambaRadixCache | Radix tree over token blocks. Recurrent-state entries attach to tree nodes with their own eviction. Leaf-first eviction. |
| SGLang HiCache | Host tier with write-through, batched or kernel-based non-contiguous transfers, and layer-ordered loading. |
| llama.cpp context checkpoints | A few full-state checkpoints per sequence for recurrent/SWA models. |
| LMCache | Layer-wise pipelined KV loading overlapped with compute. |
| GreedyDual-Size-Frequency (Cherkasova, 1998) | Size- and cost-aware eviction with O(1) aging via an inflation value `L`. |

NInfer-specific additions in the design:

1. The **in-pass tap**: the prefill pass runs each GDN layer's convolution and recurrence up to an
   exact tap into the snapshot slot and continues from it, so the tap costs no extra pass (§7.2).
2. One pinned **slab pool** for both KV and state.
3. **Dead-KV** accounting: KV that no snapshot can reach has zero reuse value.

---

## 3. Model facts that size the design

### 3.1 KV bytes

Per token, all full-attention layers, K+V including scales (from paged-kv §4.3):

| profile | per token/head | Qwen3.6/3.8-27B (16 FA × 4 KV heads) | page (64 tok) | 35B-A3B (10 × 2) | page |
|---|---:|---:|---:|---:|---:|
| BF16 | 1024 B | 64.0 KiB | 4.00 MiB | 20.0 KiB | 1.25 MiB |
| INT8-G64 | 528 B | 33.0 KiB | 2.06 MiB | 10.3 KiB | 0.64 MiB |
| FP8-row256 | 516 B | 32.3 KiB | 2.02 MiB | 10.1 KiB | 0.63 MiB |
| K8V4 | 402 B | 25.1 KiB | 1.57 MiB | 7.9 KiB | 0.49 MiB |
| NVFP4-G16 | 288 B | 18.0 KiB | 1.13 MiB | 5.6 KiB | 0.35 MiB |

MTP adds one layer's worth of pages to the bundle (+1/16 for 27B). A DFlash draft with
full-attention layers adds its own BF16 pool.

### 3.2 State image

Fixed per-sequence state (qwen3_5-model "State and numerical boundaries", dflash "Backend storage"):

| component | 27B | 35B-A3B |
|---|---:|---:|
| GDN recurrent, FP32 `[128,128,Hv]` × GDN layers | 144 MiB | 60 MiB |
| conv history, `(2·16·128 + Hv·128)·3` BF16 × GDN layers | 2.81 MiB | 1.41 MiB |
| continuation hidden | 10 KiB | 4 KiB |
| DFlash2 local rings (official config) | 40 MiB | config-derived |
| **total (DFlash2)** | **186.8 MiB** (195,897,344 bytes per host state image) | — |

One 27B snapshot equals about 91 INT8 pages (≈5.8 k tokens of KV), 166 NVFP4 pages, or 47 BF16
pages. **Snapshots dominate storage cost. Their placement is the main policy decision.**

### 3.3 RTX 5090 transfer and compute budget

These are the design's planning values. The implementation ranks and values with the Engine's
context-cost coefficients (§6.2, §11.4). On the measuring machine, whose GPU link runs at PCIe 5.0
x8, restores move 24–27 GB/s.

| operation | value used for design |
|---|---|
| HBM D2D copy of one 186.8 MiB image (read+write) | ≈ 0.25 ms |
| PCIe 5.0 x16 pinned H2D / D2H (practical) | ≈ 50 GB/s each direction |
| H2D snapshot | ≈ 3.9 ms |
| H2D 100 k tokens INT8 KV (3.38 GB) | ≈ 68 ms |
| Prefill, 27B, ~121 k context (reference median) | ≈ 4.2 k tok/s, so 100 k tokens ≈ 24 s |
| Write-through rate at 4.2 k tok/s INT8 prefill | ≈ 140 MB/s (0.3 % of PCIe) |

Consequences:

- A host-resident prefix is about 300× cheaper to restore than to recompute. **The host tier
  carries most of the reuse value.** The device tier is a latency optimisation.
- A state snapshot is cheap to create (a Device copy of the image takes about 0.25 ms) and cheap
  to move (4–8 ms over PCIe). **Snapshots can be dense. The limit is host bytes, not time.**

---

## 4. Architecture

```text
                 Frontend (gateway threads)
   tokens, media digests, boundary hints, per-block chained hashes
                          │ PreparedPrompt
                          ▼
┌──────────────────────── Engine worker (single mutation owner) ─────────────────────────┐
│ Scheduler (unchanged FIFO) ─ HybridResourceManager (the ResourceManager surface)       │
│      │ quote / reserve / progress / reclaim / prefetch / terminal settlement           │
│      ▼                                                                                 │
│ Program                                                                                │
│  ├─ PrefixIndex (model-agnostic, src/runtime/prefix_cache/)                            │
│  │    block tree ─ nodes: 64 tokens + extra key, device page ids, host slab, pins      │
│  │    snapshots attached to nodes (+ optional tail)                                    │
│  │    device LRU (tail-first)           host eviction (superseded, GDSF, dead KV)      │
│  │    TapPlanner                         CacheCostModel (prefill and H2D costs)        │
│  ├─ Qwen3.5 binding (src/models/qwen3_5/program/prefix/)                               │
│  │    HybridPrefixCache: Host slab pool, residency, restore and write-through copies   │
│  │    admission, taps, block commit, finish; StateImage parts; persistence             │
│  ├─ Device typed KV pools (unchanged layout) + active block tables (unchanged)         │
│  ├─ Device state pool: C active slots + D snapshot slots                               │
│  └─ streams: restore (dedicated), write-through (the Program's transfer stream)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Ownership against AGENTS.md boundaries:

- **Core** owns physical primitives: the paged KV cache's record-addressed Host copies, which
  copy runs of consecutive pages and slabs as one strided transfer per plane.
- **Ops** gain nothing: an in-pass tap (§7.2) calls the convolution and recurrence Ops once per
  piece, and a KV page transfer kernel (§11.2) is not implemented. Flexible taps are Device copies
  of the committed StateImage.
- **Program** owns the whole cache: exact identity, physical residency, refs, eviction, taps.
  There is no cross-layer logical/physical split, because the cache's policy decisions are
  local physical facts. In Hybrid mode `ResourceManager`, `MaterializationPlanner`,
  `SharedCapturePlanner`, portfolio value and the target/pressure machinery are not constructed
  or called; they remain the Legacy-mode implementation.
- **Runtime** keeps the scheduler and the common request contracts. `HybridResourceManager`
  presents the ResourceManager surface to the Engine core (§8.2), and `runtime/prefix_cache/`
  holds the model-agnostic index, tap planner and cost model.
- **Frontend** supplies tokens, media digests, boundary hints and block hashes. It no longer
  produces cache "candidates", evidence flags or session keys for the cache.

---

## 10. Invariants

1. Each device page group and each host slab has exactly one owner state:
   Free/Active/Cached/Filling, or Free/Node/SnapshotImage/SnapshotTail/Filling.
2. A tree node is immutable: its tokens, extra key and payload never change after insertion.
3. Every node on an active sequence's mapped path has `active_refs > 0` and a device-resident
   copy until the sequence releases it.
4. A snapshot exists only while it is valid (§5.3). Match returns only valid snapshots, and only
   with `F ≤ n − 1`.
5. Exact identity: a match implies exact equality of tokens and extra keys for every block and
   tail token. Hashes never decide equality.
6. A Filling destination is never mapped into a block table, and its readers wait on its event.
   A Filling source is never freed.
7. Taps are bit-identical to an unsplit run ending at the tap, for the same phase.
   Identity-padding for phase alignment is bit-exact.
8. `Disabled` requests leave no nodes or snapshots behind.
9. The worker is the only mutator. Transfers change residency only in `poll_transfers()` or at
   commit.
10. Cost models only rank choices. Capacity and validity checks never depend on predictions.

---
