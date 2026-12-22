# Paged KV storage

A logical token position maps to a page group. The group contains the key, value and scale planes
for every participating layer in one typed pool. The [Program](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html) manages physical storage.
The [resource manager](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html) selects reusable checkpoints and retention targets.

## Capacity at startup

The Qwen3.5 growing pools use P = 64 tokens per page. The following limits apply to the checkpoint catalog.
The [hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html) can use extra memory for reusable blocks beyond the active sequences. For maximum context S and concurrency C,
each sequence needs up to L logical pages. The main pool has M physical groups.

```text
L = ceil(S / P)
M_min = max(L, C)
M_max = C * L
M = ceil(kv_capacity / P)       for an explicit token capacity
```

An explicit capacity must cover S tokens. Its M must lie in the closed interval above.
For automatic sizing, measure free device bytes F after loading weights. Reserve headroom R.
The model planner supplies `B_min` and incremental bytes `B_step` through `SequenceCapacityCurve`.
Use the same layout builder for the curve and the final allocation.

```text
B(M) = B_min + (M - M_min) * B_step
M = min(M_max, M_min + floor((F - R - B_min) / B_step))
```

Require `F >= R + B_min`. If the bounds coincide, use the single point.
Include all selected pools, state slots, tables, workspace, persistent buffers and graph allowance.
Do not estimate capacity by repeatedly trying allocations.

```text
backend off:
    Main physical pages = M

MTP with draft window K:
    Main physical pages = M
    MTP physical pages  = M + C * ceil((K - 1) / P)

DFlash / DFlash2 with full-attention layers:
    Main physical pages        = M
    Draft Full physical pages = M
```

The extra MTP groups cover a provisional lead. Each logical address space still holds at most L pages.
A window-only draft backend needs no growing draft pool. Pools have distinct layouts and reservations.
A free group in one pool cannot satisfy another pool's reservation.

## Physical layout

All planes of a page share one physical group index g. Each plane has its own byte strides and type.
The first dimension X is D for full-width data, D/64 for INT8-G64 scales and one for FP8 row scales.
Packed NVFP4 uses D/2 code bytes and D/16 scale bytes. H is the number of KV heads.

| Pool | Plane order | Byte offset |
|---|---|---|
| Main and MTP | `[X,P,H,Nphysical]` | `d*nb0 + o*nb1 + h*nb2 + g*nb3` |
| DFlash full attention | `[X,P,Nphysical,H]` | `d*nb0 + o*nb1 + g*nb2 + h*nb3` |

Here d selects a value within the leading dimension, h a head, and o a token within the page.
For D = 256, one token in one head uses the following storage.

| profile | K code + scale | V code + scale | K+V |
|---|---:|---:|---:|
| BF16 | 512 B | 512 B | 1024 B |
| INT8-G64 | 256 B + 8 B | 256 B + 8 B | 528 B |
| FP8-E4M3FN-row256 | 256 B + 2 B | 256 B + 2 B | 516 B |
| NVFP4-G16 | 128 B + 16 B | 128 B + 16 B | 288 B |
| K8V4 | 256 B + 2 B | 128 B + 16 B | 402 B |
| BF16P | 384 B + 8 B | 384 B + 8 B | 784 B |
| SealedK4V4 | 139 B | 139 B | 278 B |
| SealedK4V2 | 139 B | 75 B | 214 B |
| SealedK2V2 | 75 B | 75 B | 150 B |

Count data and scales separately. K8V4 uses different key and value sizes. A
[sealed](https://iamwavecut.github.io/ninfer-all/docs/maintainer/sealed-kv.html) page is coded as a
whole, its scales and block means included, in one plane a role.
[Append](../../include/ninfer/ops/kv_cache_append.h) owns the persistent codec.
[Attention](../../include/ninfer/ops/softmax_attention.h) owns consumer arithmetic.

## Logical identity and replicas

```text
LogicalKVPage
├── object generation
├── content epoch
├── committed columns [0, P]
├── protected columns
├── address-space references
├── active references and writer state
├── optional Device page-group lease
├── optional Host extent membership
└── transaction pins
```

Generation protects against descriptor reuse. Epoch identifies the content version.
A lease on the device pool is different from reserved capacity and from a free page.
A replica must cover the protected prefix at the expected epoch before any reader uses it.

```text
reserve destination
  -> copy page payload
  -> verify epoch and committed coverage
  -> publish replica
  -> release source when no longer required
```

Keep source and destination alive through the transfer. Reclaim a descriptor only after the last membership,
reference, writer, reservation and pending transfer has gone. Charge shared pages once, including at release.

### Host replicas and directly addressable pages

Inactive checkpoints can store packed replicas in a shared pinned `HostKVArena`.
Each extent retains its pool type. Count actual packed bytes and allocator geometry.
Restoring a replica needs device capacity.

`--kv-host-mib` instead maps whole trailing allocation granules of main and MTP planes into pinned host memory.
The virtual address, block table, graph and stored bits stay the same. Kernels access the mapped pages over PCIe.
Keep boundary granules on the GPU. Reserve up to two granules per plane for alignment.
Allocate device groups first. Lend only device-backed granules to vision or expert caches.

This tier requires one GPU, device experts, native Linux and no full-attention DFlash pool.
Windows and WSL2 use WDDM accounting. Longer host-backed prefixes increase traffic on every decode.
Check [context settings](https://iamwavecut.github.io/ninfer-all/docs/memory.html#context-and-memory) before enabling it.

## Sequence lifetime

Each active sequence owns its main address space and any selected backend address space.

```text
KVAddressSpace
├── ordered logical-block -> LogicalKVPage membership
├── committed frontier
├── checkpoint-protected frontier
├── active/inactive state
├── active growth reservation
└── optional execution-row lease
```

- **Entitlement** bounds materialization. The default covers the prompt and effective output budget.
- **Membership** tracks mapped logical pages. Prefill or a draft can map pages ahead of committed data.
- **Committed frontier** limits the canonical prefix available to consumers. Never read a rejected suffix.

With `--kv-lease-growth`, reserve the current frontier, a bounded window of about 4,096 tokens and a per-lane cushion.
Recheck at every decode boundary. Keep room for the next step and forced control span.
If growth fails, finish with a length limit at the covered frontier. Never launch beyond the entitlement.

### Activation and sharing

```text
create or claim destination address spaces
  -> reserve every typed pool
  -> restore required Host-only pages
  -> Move or Fork memberships
  -> create private partial tails when required
  -> lease execution rows
  -> publish complete table mappings
  -> publish Active sequence
```

Move a private continuation when the source can surrender ownership. Fork a shared checkpoint by
referencing its immutable full pages. Give the writer a private copy of a partial tail.
For example, 1,000 tokens occupy 15 complete pages and 40 columns of the next page.
Protect those 40 columns before appending. A mutable page can have only one writer.
Account for the new destination before releasing any reference.

Prefill and decode reserve and materialize each pool independently. MTP can run ahead of main KV.
DFlash full attention can lag behind. Commit the accepted frontier of each pool and trim trailing mappings.
Rejected bytes in a retained page remain unreadable until overwritten.
On deactivation, drop active row leases and unused reservations. Retain only checkpoint coverage or release membership.
Fixed rings and transient verification K/V follow the model schedule outside this growing-page interface.

## Consumer views and graphs

```text
PagedKVLayerView
├── k_pages / v_pages
├── optional k_scale_pages / v_scale_pages
├── block_table          I32 [Nlogical]
├── head_dim
├── num_kv_heads
└── storage
```

```text
PagedKVBatchLayerView
├── shared layer planes
├── block_tables         I32 [Nlogical, C]
├── head_dim / num_kv_heads
├── storage
└── table_rows[B]        separate Op input
```

Map the sequence ordinal through the selected execution row. It is independent of the model's positional encoding.

```text
logical_block = position >> 6
page_offset   = position & 63
physical_page = block_table[logical_block]
```

Kernels consume the paged views directly. Keep table and plane addresses stable across graph replay.
A table row is an execution lease. Do not retain it as the identity of a sequence or checkpoint.

```text
materialize all required pages
  -> update host-side membership
  -> publish one contiguous table slice
  -> launch/replay consumer on the ordered stream
```

Synchronize transfers before consuming a replacement. Never change a live mapping under an in-flight kernel.
See [device pools](../../src/core/paged_kv_cache.h), [logical membership](../../src/models/qwen3_5/program/storage/kv_store.h),
[host extents](../../src/core/host_kv_arena.h) and [transactions](../../src/models/qwen3_5/program/transactions/).
同一 boundary新增多个 pages或重新激活完整 membership时使用批量 publication。Mapping update必须先于
consumer，且 replay in-flight期间不得改写同一 row。

---

## 12. 核心不变量

1. 每个 Device page-group lease 在所属 pool 中至多承载一个 logical page replica。
2. 同一 pool 只组合共享 frontier、lifetime、page size与allocation语义的planes。
3. 一个 pool 的 K/V/code/scale planes 对同一 logical block 使用同一个 page-group ID。
4. Device occupancy 按 allocated leases与reservations计数；logical aliases不重复计费。
5. Logical page identity、content epoch与physical page ID彼此独立。
6. Valid frontier精确到token；page boundary不改变Attention或checkpoint语义。
7. Published checkpoint所需coverage不可被writer覆盖；任一logical page至多一个writer。
8. Shared full pages immutable；non-aligned writable tail先建立private COW page。
9. Host/Device replacement在copy与epoch/coverage验证完成后才发布。
10. Active entitlement在terminal release前不进入global available capacity；启用`kv_lease_growth`时它只在
    decode-round边界按需增大，并由该request的bounded completion归还。
11. 一个GPU execution unit内membership、block tables、replicas与read frontier稳定。
12. Inactive address space不占execution row；execution row不拥有logical pages。
13. Main与backend pools分别reserve、materialize、commit和truncate。
14. Growing-cache consumer只通过paged view和block table访问KV，不取得allocator或ownership authority。
15. Kernel correctness不依赖physical page ID连续性，也不通过gather建立request-contiguous KV。
16. Checkpoint可复用性由完整target continuation证明，KV page存在本身不构成hit。
17. 每个decode或forced launch所需的覆盖在round boundary上已被entitlement满足；shortfall不通过异常离开该步。
18. Block table publication的H2D在stream执行到它时才读取该execution row的pinned shadow。同一row的后续
    publication（包括release后下一个owner的publication）改写与仍在队列中的copy重叠的shadow entries之前，
    先等待该copy完成；不重叠的entries不等待。每个rank副本各有一个fence，event属于该副本所在device。

---

## 13. 实现位置

| 职责 | 主要位置 |
|---|---|
| Device page pools、reservations与execution tables | `src/core/paged_kv_cache.*` |
| closed K/V data/scale plane schema | `src/core/paged_kv_storage.h` |
| Host packed page layout与arena | `src/core/host_kv_arena.*` |
| logical pages、references与address spaces | `src/models/qwen3_5/program/storage/kv_store.h` |
| Host extent membership | `src/models/qwen3_5/program/storage/host_kv_store.h` |
| Program-level KV transition | `src/models/qwen3_5/program/transactions/` |
| model pool layout与capacity curve | `src/models/qwen3_5/program/planning/startup.cpp` |
| public paged consumer views | `src/core/paged_kv_cache.h` |
| growing-cache Ops | `include/ninfer/ops/`, `src/ops/` |

Exact model state 和 backend mathematics 见
[Qwen3.5 model](qwen3_5-model.md)与 [DFlash](dflash.md)；persistent KV codec 和 causal consumer
numerical contract 由上表中的 growing-cache Ops 定义。路径用于定位当前实现，不把文件或类名本身提升为
外部接口。


## KVMem integration working set

The optional `EngineOptions::kvmem` integration separates the logical context ceiling from
native physical capacity. `selected_tokens` (B) and `reserve_tokens` (R) are independent
64-token multiples; explicit Main capacity is C*(B+R), where C is the configured concurrency.
Each request owns at most B+R tokens. A prefill chunk must fit R. `host_bytes`
(H) bounds retained native packed records, including code and scale planes. State images,
workspace and optional diagnostic readback buffers are accounted separately from H.
Admission rejects a request whose maximum legal history can exceed H before publishing
it Active. The same FIFO resource manager temporarily blocks admission when existing active
reservations leave insufficient H; terminal retirement releases that reservation. Inactive
histories are evicted before admitting a request, never at the expense of another active request.
An explicit budget limit does not take the worker offline.

Program remains the sole device allocator and reservation owner. At a safe execution
boundary `WindowMemoryBackend` exposes the logical catalog to the portable KVMem
`MemorySession`; preparation reserves host destinations, spill completes before pages are
recycled, and publication advances the compact view only after restore completes. A failure
after destructive page reuse invalidates that attempted sequence. Original RoPE positions
are never derived from the compact table or rewritten during transfer.

The initial bridge reconstructs the compact native address space and stages retained pages
as well as evicted pages. Its preparation therefore accounts for those additional host
records in H; current completed records are reused. `verify_transfers` additionally checks
native payload and recurrent-state bytes and is disabled for ordinary product execution.

Durable KVMem records use ordinary pageable RAM. Program owns one reusable pinned transfer
buffer, bounded by B+R native page payload bytes, rather than registering every history page
with CUDA. Spill synchronizes into that buffer before copying bytes to the archive; restore
copies archive bytes into the same buffer before native H2D transfer. This avoids pinned
allocation count/volume growing with logical history. The checkpoint state image and optional
diagnostic readbacks remain separately bounded pinned allocations. This archive is separate
from the native prefix cache's HostKVArena described above.

The integration admits all nine native KV profiles: BF16, INT8, FP8, NVFP4, K8V4,
RK8V4, RK4V4, RK4V4-E8 and RK2V4-E8. Ordinary and fixed/adaptive MTP1..15 support
1..8 text or resident/CPU Vision lanes. Ngram requires MTP; C2..8 cap valid requested
widths 16..63 to 15 at startup, while C1 preserves them. The disabled persistent
KVMem snapshots have been replaced by process-local active/idle SSD tiering. Fast prompt
Attention admits INT8/RK8V4/RK4V4/RK4V4-E8/RK2V4-E8 text and resident/CPU Vision
with the same C1..8 limits. Concurrent prefill remains rejected. The native prefix catalog is disabled.
Legacy lookup drafting is disabled by policy: nonzero `--lookup-ngram` is rejected by
serving and Engine validation with a pointer to `--ngram-draft-tokens` and
`--ngram-min-match`. The Windows KVMem launcher also rejects explicit lookup flags.
The additional profiles only register layout identities and relax admission; page
transfers use the existing physical plane schemas without requantization. Representative
functional qualification is recorded in the [additional KV report](../../../../docs/other-kv-admission-validation-20261006.md);
unqualified combinations are not release capability claims. Post-RMS/pre-RoPE
block sums feed the portable mean-K selector. The
frontend supplies an exact last-user token span. When the input exceeds B+R, Program captures
its complete native StateImage immediately before that query, probes Q once, restores the
checkpoint and selected original-position KV, then replays the query before emitting the first
token. Internal replay has its own scheduler service budget and does not duplicate prompt progress.

NVFP4 is source-enabled. Focused codec, sparse Attention (including poisoned unwritten
scale bytes), payload and option tests passed on the RTX 5050 Laptop. Bonsai at B128/R128
passed ordinary execution, MTP1 eager and MTP4 CUDA Graph generation, Host restoration,
reuse, output boundaries and cancellation recovery. The MTP runs used the existing
D3D12/WDDM option and FP16 GDN with ngram disabled; default CUDA capacity rejected the
Q8 MTP load. RTX 5060 Ti / IQ3S then passed the 229-case NVFP4 qualification: fixed
MTP0..4 eager/Graph, Host sessions, C2/C4 text, resident vision, cold restart/faults
and retrieval through the 128K target. Three B32768/R16384 MTP4 Graph cold starts
and long-input HTTP reuse/cancellation passed with FP16 GDN and default CUDA
allocation. Ngram and lookup stayed disabled. These results apply to the tested
local source/model/build; performance and package release are separate. See the
[qualification report](../../../../docs/nvfp4-kvmem-validation-20261004.md).
It uses the existing
native group-16 e2m1 codec for both Main and MTP K/V; each D256 head has two 128-byte
code planes and two 16-byte raw E4M3 scale planes per token. The bridge advertises
`ninfer.nvfp4-g16.page.v1` and preserves all four planes byte-for-byte through spill,
compact restore, retained sessions and cold snapshots. The existing execution identity
includes the KV storage enum, so INT8/RK8V4 snapshots cannot seed an NVFP4 execution.
BF16 pre-RoPE mean-K/Q statistics and accepted-prefix folding are unchanged. NVFP4
uses INT8's ordinary/fixed-MTP, text-concurrency and resident-vision restrictions;
it does not enable adaptive MTP, concurrent images or a separate MTP attention window.

K8V4 uses the existing `Fp8KeyNvfp4Value` codec for both Main and MTP. K has
256 FP8_E4M3FN code bytes and one FP16 row scale (2 bytes); V has 128 packed
NVFP4 code bytes and sixteen raw E4M3 group-16 scales. The 402-byte D256 payload
has asymmetric scale extents and dtypes, so page transfers derive each plane
independently. Both K and V use the native normalized D256 Hadamard. Its layout
identity is `ninfer.k8v4-fp8-nvfp4.page.v1`; the existing execution identity
also records the storage enum, isolating cold records from NVFP4 and INT8.
It follows the same ordinary/fixed-MTP, concurrency and resident-vision gates
as INT8. The compact 26-run IQ3S/5060 Ti qualification covers MTP0 eager/Graph,
MTP1..3 Graph, MTP4 eager/Graph, C4 pressure, vision, cold faults/format isolation,
8K/32K retrieval and one B32768/R16384 MTP4 Graph serving start. Ngram/lookup
were disabled; this is functional qualification, not a complete Cartesian
matrix or performance comparison. See the
[K8V4 report](../../../../docs/k8v4-kvmem-validation-20261004.md).

An input that fits B+R instead captures a reusable prefix immediately before its final input token
when history reuse is enabled. This capture does not trigger Q probing or replay. Keeping one
suffix token lets ordinary sampling and the MTP boundary bridge run normally on a repeated input.
Its native KV payload is included in admission's Host reservation even without device page pressure.
A short-prefix checkpoint past the incoming last-user boundary cannot seed a long-input query
probe with a different query; that transition uses an earlier legal checkpoint or recomputes.

Each retained session shares one native Host archive among at most three complete checkpoints:
the pre-query/input fallback, the normal finished execution endpoint, and one exact Frontend
reconstruction boundary (generation opener or canonical thinking close). Each owns its StateImage,
exact input identity, compact resident view and partial-page mean snapshot. The endpoint excludes
the last output token when that token has not executed. MTP/recurrent state and persistent
statistics cover the same frontier; unlicensed verification columns never enter a checkpoint.
Speculative thinking-close capture folds only the licensed prefix, saves that complete state,
then restores the base before the normal accepted-prefix fold. No output-text scanning is used.

Reuse chooses the furthest exact token/position/execution-identity match. For a long same-query
tool continuation, a complete matching last-user span also proves the frozen query attachment;
restore retains Q and the captured selected view and appends only the new suffix. Ordinary B/R
pressure may reselect with that Q. A changed query cannot reuse a post-query checkpoint and instead
uses the pre-query probe/replay route. Restoring an earlier checkpoint revokes all later checkpoints
before shared archive rows can be overwritten. Optional endpoint/reconstruction capture failure
preserves the earlier complete fallback. Host admission reserves the entire legal execution
history when endpoint reuse is enabled, including short inputs.

The bounded Host directory (`retained_sessions`, default 4, maximum 16) can restore a checkpoint
only when its session key, exact token prefix, backend/layout identity and execution stamp match.
It restores the captured KV view and
uses original-position chunk boundaries. A mismatching edited history discards that cache
and prefills from the beginning. Named histories use Engine publication order, including a
high-water mark for active updates, so an older late finish cannot replace a newer update.
A request with `update_session_index=false` does not consume or replace its named retained source.
Cancellation may retain the earlier trusted checkpoint,
never the partially generated endpoint. Optional cold snapshots extend named text histories
across process restarts; they do not enable cross-backend state transport. The generic
MemoryBackend descriptor does not advertise a portable checkpoint codec.

MTP native records contain both Main and MTP packed planes. They transfer only when their
committed frontiers agree. Verification captures one represented key per candidate column;
only the final Frontend-accepted prefix is merged into the request's mean-K. Batched rows never
share a logical frontier. RNG and RoPE use logical positions independently of compact KV addresses.
Restoring a checkpoint rebuilds the final MTP row with the new suffix token, because exact prefix
identity alone does not prove the next-token embedding used by that row. The rebuilt row becomes
durable before a later query rewind can restore the same boundary.

`MemorySummary::kvmem` reports current payload, mean-statistics, checkpoint-image and transfer-staging bytes
separately. Engine copies these host-only gauges into its ordinary published runtime snapshot,
so service status polling acquires no execution lock and performs no device queries. History
transfer counts follow the live/retained histories; they are not process-lifetime counters.
Directory hit/miss/eviction counts are monotonic. Active Host reservation bytes are reported
separately from materialized payload bytes. Native page/state accounting remains in the resource manager.

Ngram copy proposals are available with fixed or adaptive MTP on 1..8 active text or
resident/CPU Vision requests across all nine admitted KV profiles. They index the committed
logical token ledger, never compact slots or rejected drafts. Candidate storage covers
max(neural, ngram)+1 verification columns, and R must fit max(neural, ngram)+neural native
append rows. Both neural and copy graph families use B+R attention capacity while retaining
logical RoPE and RNG positions. Only the final Frontend-accepted prefix contributes persistent
mean-K statistics. Valid ngram widths 16..63 are capped to 15 at startup for C2..8 because the
native concurrent GDN workspace has 16 verification columns. C1 preserves the requested width.
Representative image/copy/concurrency qualification is linked from the parent
[capability reference](../../../../docs/multi-backend.md). The earlier K8V4 CPU-image/C1/adaptive15/
ngram63 cold/restored newline difference remains unresolved; admission does not claim that
observation is fixed.

Resident or CPU vision supports 1..8 active requests. CPU image encoding remains serialized. Complete image pages are mandatory alongside
the sink and append tail; admission rejects images that cannot fit B. Prefix identity includes
media content, token types and all MRoPE axes. Query replay rewinds use of the retained encoded
payload (CPU replay joins an outstanding encoder and re-encodes retained media), and MTP
boundary rebuilding consumes the same multimodal bridge. Host staging includes the shifted
MTP column even when Main has zero visual columns. Video and overlay vision remain outside
the supported KVMem combinations.

Paired Engine `disk_path`/`disk_bytes` (or serving `--kvmem-disk-path`/`--kvmem-disk-mib`)
enable the common ephemeral SSD tier. H bounds native RAM records, D bounds native cold
records plus idle checkpoint attachments. Active and retained histories move the same record
owners. Main/MTP planes and scales remain native; active mean/query statistics stay in RAM.
Admission reserves transition headroom for every lane. Queue jobs own only CPU data; Program
publishes completed bytes at its existing engine boundary. Disk-waiting and cancelling lanes
yield while peers run. A failed physical write retains its RAM source and surfaces a
request-local storage error; optional history restoration can replay the quoted prefix.
Pinned state images remain engine-owned, including while an idle writer borrows their bytes.
These files are not imported across process starts. The replaced KVMem snapshot serializer is
removed; the independent native non-KVMem prefix-cache disk implementation remains intact.
Windows and WSL library evidence, GPU scope and pending performance gates are tracked in the
parent [active tiering plan](../../../../docs/active-kv-tiering-plan.md).


The parameter-extension qualification used 12 configurations and three native diagnostic
launches (18 model launches total, including three qualification retries) on RTX 5060 Ti
with the IQ3S artifact. Fixed MTP5/15, adaptive eager/Graph,
RK8V4 C2/C4 and resident images, INT8/RK8V4 fast text prefill, and CPU Vision ordinary/MTP15
passed. CPU query replay joins a prefetched worker before dropping its old cursor association,
then re-encodes retained query payloads through the existing host bridge. An inherited zero-Main,
one-shifted-MTP Host staging defect was reproduced in native mode and fixed with user approval;
the aligned native boundary and remaining KVMem CPU/MTP query cases passed. CPU/MTP admission
overflow was not rerun; it is covered by CPU ordinary in this campaign. Overlay remains rejected.
That historical qualification used the then-enabled text/C1/profile-off cold-snapshot contract;
those historical persistent snapshot entry points do not describe the current ephemeral tier.
See the parent [qualification report](../../../../docs/parameter-admission-validation-20261004.md).

The fast-prompt admission extension changes only Engine/serving/launcher gates.
The existing INT8-family prompt kernels support all five key/value profiles above;
BF16/FP8/NVFP4/K8V4 do not select that fast kernel. `ninfer_p1_sparse <format> fast`
requires the actual prompt/fast route before comparing T65/127/128/129 sparse and
page-boundary outputs to the maintained independent oracle. Real-model image,
MTP/ngram, restoration and cancellation evidence is in the
[fast-prefill report](../../../../docs/fast-prefill-admission-validation-20261006.md).
