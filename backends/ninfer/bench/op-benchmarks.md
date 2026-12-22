# Linear and recurrent benchmarks

Prepare fixtures and measure projections, embedding and GDN operations.

[Return to Benchmarks](https://iamwavecut.github.io/ninfer-all/bench/)

## Op benchmark fixtures and cold cache

Op benchmark operands are reproducible pseudo-random data, never constant byte patterns. BF16/FP32
activations hash every element index with a per-operand seed, and `bench/ops/quantized_weight.cuh`
packs format-correct random weights: signed per-group codes in the RowSplit low/high planes (Q4,
Q5, Q6, Q8, T2) with FP16 scales, random E2M1 codes with swizzled E4M3 group scales for NVFP4, and
E4M3 codes with BF16 row scales for FP8. Constant weights compress, cache and toggle differently
from a checkpoint and draw less power, which on Ampere can raise clocks; route tables tuned on
them were tuned on a workload the Engine never runs.

A cold sample evicts L2 by reading a 256 MiB buffer (`bench::flush_l2`). Writing it, as the
harness did before, left an L2-sized dirty working set whose write-back DRAM traffic was charged
to the measured Op. Timings taken before this change, with constant weights or write eviction,
are not directly comparable to new ones.

## Linear Op benchmark

`ninfer_linear_bench` measures only the public pure `linear()` contract. It supports Q4, Q5, Q6,
Q8, registered BF16 weights, and NVFP4 and FP8 at their registered problems or at any other shape
their runtime-shape routes take (whole 128-row and 256-column units for NVFP4, 64 and 512 for FP8).
Existing formats use `--policy a16`; NVFP4 additionally supports `--policy a4`, and
FP8 supports `--policy a8`. Each permission lets the production resolver select the qualified
route for the exact geometry and T. `--out fp32` writes FP32 results, a tensor-parallel rank's
partial sums, for the formats whose Linear writes them. LinearAdd, LinearSwiGLU,
LinearPair, Attention/GDN projections, and sparse MoE remain separate semantic Ops and are not
benchmark modes here.

This is a long-lived public benchmark: every timed and profiled point calls `ninfer::ops::linear`
and lets production dispatch choose the implementation. Candidate crossover work uses a
task-local temporary sweep, puts the winner or boundary in production dispatch, and deletes losing
candidates and temporary controls afterward; private launchers and route forcing do not belong in
this retained benchmark. An Op-scoped Linear qualification uses this benchmark directly and does
not load an artifact or invoke the target, Program, Engine, or round benchmarks documented
elsewhere in this file.

Build the benchmark and measure one exact production point:

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype nvfp4 --policy a4 --n 14336 --k 5120 --t 1024
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype fp8 --policy a8 --n 14336 --k 5120 --t 1
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype fp8 --policy a8 --n 16384 --k 5120 --t 1024
```

Linear tuning measures every valid T through 128 and the two bulk anchors, 512 and 1024
([Op development](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html)). Respect each Op's extent alignment; these
measurement targets do not limit supported T. Where a boundary between schedules should sit is a
separate question that `ninfer_linear_schedule_bench` answers: it times every candidate launch of a
shape at the same column count, including candidates the shape table never selects, and names the
one the table routes to:

```bash
./build/bench/ninfer_benches ninfer_linear_schedule_bench q4:131072x5120 --repeat 11 --spread
./build/bench/ninfer_benches ninfer_linear_schedule_bench q8:2048x16384 --tokens 24,32,40,48 --only k32,mma
```

A tensor-parallel share has no shape table; `ninfer_tp_share_linear_bench` times the Q4/Q5
runtime-shape routes against the other small-T schedules at a share's rows and K, into BF16 or an
FP32 partial:

```bash
./build/bench/ninfer_benches ninfer_tp_share_linear_bench q4 4352 5120 fp32 --tokens 1,2,3,4,8 --repeat 21
./build/bench/ninfer_benches ninfer_tp_share_linear_bench q5 5120 1536 fp32 --tokens 1,4,8
```

`ninfer_gguf_cpu_rows_bench` times the host CPU's GGUF expert rows (`ops::gguf_cpu_rows`, the CPU
share of host or disk experts' misses) on random stored blocks in a working set far larger than the
caches, read in row order by one thread or by several that split the rows. It reports rows a
second, stored bytes a second and nanoseconds a row for each format, token count and thread count;
`test_gguf_expert_cpu` checks the products. Use `--backend avx` to measure the AVX and SSE4.1
route on an x86 CPU that also supports newer instructions. Use identical shapes, thread counts
and working sets for the scalar comparison.

```bash
./build/bench/ninfer_benches ninfer_gguf_cpu_rows_bench --formats IQ3_S,IQ1_M,Q2_0 --tokens 1,2,8 --threads 1,16
./build/bench/ninfer_benches ninfer_gguf_cpu_rows_bench --formats IQ4_NL,Q2_0 --k 640 --backend scalar
./build/bench/ninfer_benches ninfer_gguf_cpu_rows_bench --formats IQ4_NL,Q2_0 --k 640 --backend avx
```

`ninfer_gguf_linear_bench` times dense GGUF products through the public Linear and LinearSwiGLU Ops
(the vector kernels up to their width, the integer matrix kernel above) of one block type
(`--format`: any of the vector kernel's, `ptq1_0` by default) at the Qwen3.8-27B text tower's
shapes: the [gate; up] pair of 2 x 17,408 rows, the down product of 5,120 rows over 17,408, the GDN
input rows (10,240 and 6,144 over 5,120) and the 5,120-row output product over 6,144. Each point
quantizes its activation inside the timing and starts after a 256 MiB read that evicts L2, as a
decode step reads each layer's weights from DRAM; it reports the median of 30 samples, the kernel
family and the weight bytes a second. `ninfer_linear_gguf_test` checks the products. Its resolution
is about 1 µs on an RTX 3090 and 2 µs on an RTX 5090, so a change of a few percent on one product
needs whole-model decode to settle:

```bash
./build/bench/ninfer_benches ninfer_gguf_linear_bench --format ptq1_0 --tokens 1,2,4,8,20,24,32
```

`ninfer_gguf_moe_matrix_bench` times a wide call's routed experts at DeepSeek-V4.1-Flash's shapes
(or those `--hidden`, `--width`, `--top-k` and `--experts` give) on the integer matrix kernel and on
the vector kernel in groups of eight columns, for each block type `--formats` lists (`all`: every
type with both routes), each projection with its activation's quantization, over random routes to
distinct experts. It reports both times, the active experts' weight bytes a second and the ratio;
`ninfer_linear_gguf_moe_iq1m_test` checks IQ1_M's products on both routes. In one process a format
timed after another can run its matrix kernel slower: on an RTX 4090 with 384 experts, IQ1_M's gate
and up took 5,167 µs at 256 tokens alone and 6,426 µs after IQ1_S, and 5,359 and 6,631 µs at 544
tokens; with 192 experts and 2048 tokens they took 6,644 µs alone and 6,567 µs after IQ2_XS and
IQ2_XXS (both runs traced by Nsight Systems). Time one format per process:

```bash
./build/bench/ninfer_benches ninfer_gguf_moe_matrix_bench --formats IQ1_M --tokens 64,512,2048
```

The route table of the GGUF MoE families' decode calls of 9 to 64 tokens (`kMoeRouteFits` in
`src/ops/linear/gguf/ggml_bridge.cu`, read by `gguf::moe_vector_matrix_ratio` and
`gguf::moe_vector_call_pays`) is fitted from runs of this benchmark at each family's expert shape,
`--tokens 8,9,12,16,24,32,48,64`, by `tools/bench/gguf_moe_route_table.py`. It takes each run's
output with the shape it ran (file:hidden:width:top_k:experts) and prints the table's rows:

```bash
python3 tools/bench/gguf_moe_route_table.py flint.txt:2048:512:6:256 gemma4.txt:2816:704:8:128 \
    inkling.txt:3072:1152:8:128 ds.txt:5120:2304:6:384
```

A continuous small-T sweep reuses one packed weight and one maximum-T activation/output
allocation:

```bash
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 \
  --sweep 1:128:1 --csv-out profiles/bench/q4_4096x5120_t1_128.csv
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype q4 --policy a16 --n 3456 --k 1152 \
  --sweep 4:512:4 --csv-out profiles/bench/q4_vision_qkv.csv
./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype q8 --policy a16 --n 248320 --k 5120 \
  --sweep 48:65:1 --warmup 5 --repeat 30
```

The registered suites run representative public Linear shapes for one or both exact products.
They are compact performance surveys, not copies of the production selector or numerical test
matrix:

```bash
./build/bench/ninfer_benches ninfer_linear_bench --suite qwen3_6_27b
./build/bench/ninfer_benches ninfer_linear_bench --suite qwen3_6_35b_a3b
./build/bench/ninfer_benches ninfer_linear_bench --suite all
```

When a point group includes `T=1`, `T1_lin_x` reports the calculated ratio
`T * median(T=1) / median(T)`. It is a scaling reference from one public `T=1` benchmark point,
measured with the configured warmup and repetitions; the benchmark never issues T sequential
`T=1` launches as a substitute workload.

For NCU, `--profile` performs setup, warmup, and the L2 flush before enabling the profiler, then
captures exactly one public Linear call. Nsight Compute shows the source beside the SASS only for a
build with `-DNINFER_CUDA_LINEINFO=ON`. Profiling a whole model under NCU can stretch one device
wait past 120 s; `NINFER_DEVICE_STALL_SECONDS=0` ([Device stall
watch](https://iamwavecut.github.io/ninfer-all/docs/memory.html#device-stall-watch)) keeps the process alive and keeps the stall probe's
kernel out of the profile. That call may emit one or more production-selected kernel
launches:

```bash
ncu --profile-from-start off --set full \
  ./build/bench/ninfer_benches ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8 --profile
```

`--execution eager` (default) times the complete public call with CUDA events;
`--execution graph` captures that same call and times one replay. Both include every kernel the
Op emits. CSV records `execution` and, for Graph measurements, `graph_nodes`; the terminal header
also records execution mode and CUDA runtime. `--profile` follows the selected execution mode.

For short Ops, `--execution graph --graph-calls N` captures N serial calls (1..64, default 1).
Latency and calculated work rates are normalized per call; CSV `graph_nodes` counts all nodes in
the bundle and `graph_calls` records N. The cache flush occurs only before the bundle, so later
calls reuse cached inputs. These rows are labeled `cold-before-graph-bundle` and omit DRAM/read
percentages and the DRAM memory floor. Multiple calls are for timing and cannot be combined with
`--profile`, which always captures one complete public call.

Every ordinary sample is cold-cache: a 256 MiB L2 eviction read completes before the timed
interval. Reported effective bandwidth uses the encoded weight planes once, one BF16 activation
read, and one BF16 output write. Reported FLOPs are the mathematical `2*N*K*T`; neither metric
copies route-private tile, replay, padding, split, schedule, host-launcher, or kernel-instance
behavior. The fixed RTX 5090 memory reference is `1792 GB/s` DRAM bandwidth. Because `AllowA4` is
a permission rather than an execution-profile label, the long-lived benchmark does not infer or
report private activation compute or Tensor Core utilization. `READ_%` additionally compares the same one-read model
bytes with the measured `1674.5 GB/s` pure-read ceiling from `tools/hbm_bandwidth_probe.cu`; it is
the practical utilization measure for read-dominated points. Physical traffic and instruction
utilization still require NCU.

## LinearTopK Op benchmark

`ninfer_linear_topk_bench` measures the complete public projection-plus-stable-top-16 Op for the
Q8 and row-FP8 full heads and the mapped Q4 optimized head. Its independent matrix-column axis is
`U`; the default sweep covers every `U=1..120` needed by variable-width DFlash2 proposals. A fixed
positive `--columns U` also exercises larger matrices; `--columns U,...` selects a representative
set without a full sweep. Codes and stored scales vary across the physical head, including signs,
so ranking is not timed only on identical weight rows. Each sample replays the complete Op in a
CUDA Graph after a 256 MiB L2 eviction read; projection, partial-key reduction, workspace counter
initialization, and final ids/scores publication are included. Defaults are 8 warmups and 60 samples.
Reported logical bandwidth counts the encoded head once, useful FLOPs count candidate-eligible rows, and
workspace bytes and Graph nodes describe the actual public call. These are Op measurements.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_linear_topk_bench
./build/bench/ninfer_benches ninfer_linear_topk_bench --profile q8-full --columns 7
./build/bench/ninfer_benches ninfer_linear_topk_bench --columns 1,7,16,24,64,120 --repeat 25
./build/bench/ninfer_benches ninfer_linear_topk_bench --profile fp8-full --columns 120
./build/bench/ninfer_benches ninfer_linear_topk_bench --profile q4-optimized --columns 129 --repeat 60
```

## CandidateSelectorPath Op benchmark

`ninfer_candidate_selector_bench` measures the complete public conditional selector for
`K=1..15`, `B=1..8`, 16 candidates and rank 256, with full BF16 codebooks `[256,248320]`.
The default sweep covers all K/B pairs in greedy, stochastic and mixed modes (B=1 omits the
redundant mixed case). Each cold-cache CUDA Graph sample follows a 256 MiB L2 eviction read.
It reports the selected route's required caller workspace and actual Graph node count. The timed
interval includes all device work of the complete public Op; fixture allocation and setup are outside it.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_candidate_selector_bench --warmup 8 --repeat 60
./build/bench/ninfer_benches ninfer_candidate_selector_bench --steps 15 --batch 8 --repeat 60
```

## Embedding Op benchmark

`ninfer_embedding_bench` measures the public quantized embedding profiles: Q6 `[248320,5120]`,
Q8 `[248320,5120]`, Q8 `[248320,2048]`, and row-scaled FP8 `[248320,5120]`. The default sweep is
T=1..128; `--tokens` selects other matrix extents. This is an Op column domain, independent of a
particular speculative algorithm's draft count.

The fixture initializes nonuniform valid code planes and positive stored scales at the complete
registered table shape. `--id-pattern normal` uses tokenizer-addressable IDs. `masked` generates
an anchor followed by masks at the explicit `--block-width` period: 248070 for D=5120 and 248077
for existing Q8/D=2048. Use T=B*W to measure complete proposal blocks. CSV reports unique IDs,
logical per-token bytes, execution/cache mode, Graph nodes/calls, scratch, and median/min/p95.

Each default interval contains one public Op. Cold mode evicts 256 MiB of L2 before timing;
`--graph-calls 32 --execution graph --cache warm` measures repeated public calls in one Graph and
normalizes per call. A cold bundle flushes only before its first call. `--profile` uses one public
call of one format and one extent for kernel profiling.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_embedding_bench --format q8-d5120 --execution graph --cache cold
./build/bench/ninfer_benches ninfer_embedding_bench --format fp8-d5120 \
  --tokens 8,16,24,32,40,48,56,64 --id-pattern masked --block-width 8
./build/bench/ninfer_benches ninfer_embedding_bench --format fp8-d5120 \
  --tokens 16,32,48,64,80,96,112,128 --id-pattern masked --block-width 16 \
  --cache warm --graph-calls 32 --csv-out /tmp/embedding.csv
./build/bench/ninfer_benches ninfer_embedding_bench --format fp8-d5120 --tokens 128 --profile
```

## Batched feature scatter benchmark

`ninfer_scatter_bf16_batch_bench` measures five public `scatter_bf16_batch` calls. Each copies
one `[D,W,B]` source into a different D-row slice of the same `[5*D,W,8]` parent pool; default
D=5120 matches DFlash2 feature capture. The calls use nonuniform exact BF16 bit patterns,
permuted lane IDs and `--counts full|one|ragged|zero`. The measurement is the sum of five
consecutive captures, without intervening model layers; it does not establish Engine latency.

CSV reports live columns, bytes, zero scratch, Graph nodes/calls and median/min/p95 latency.
`--graph-calls 32 --cache warm` repeats the entire five-call capture in one Graph and normalizes
time per capture, so a bundle has 160 kernel nodes. Cold mode flushes 256 MiB before the timed
interval, not between the five calls or individual repetitions within a bundle.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_scatter_bf16_batch_bench --widths 1,2,8,9,16 --batches 1,8 --counts full
./build/bench/ninfer_benches ninfer_scatter_bf16_batch_bench --widths 2,8,16 --batches 1,8 \
  --counts ragged --cache warm --graph-calls 32 --csv-out /tmp/feature-scatter.csv
./build/bench/ninfer_benches ninfer_scatter_bf16_batch_bench --widths 16 --batches 8 --profile
```

## RMSNorm Op benchmark

`ninfer_rmsnorm_bench` measures public RMSNorm, with `--kind dflash2_hidden` for plain D=5120,
`hidden27` for offset D=5120, and `target_q27` / `target_k27` for offset D=256 with 24 / 4 heads.
The existing DFlash, 35B target and GatedRMSNorm profiles remain selectable in `--help`.
`--tokens` supplies aggregate matrix columns, independently of the speculative block width.
Inputs and gains are nonuniform represented BF16 values. CSV reports actual geometry, Graph
nodes/calls, zero scratch, logical bytes and median/min/p95 public-call latency.

Cold mode flushes 256 MiB before each measured interval. Warm Graph bundles avoid host launch
gaps and normalize time per public call; a cold bundle flushes only before its first call.
`--profile` brackets one public call with CUDA profiler start/stop.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_rmsnorm_bench --kind dflash2_hidden --tokens 1,8,16,32,64,96,128,2048
./build/bench/ninfer_benches ninfer_rmsnorm_bench --kind target_q27 --tokens 1,8,16,32,64,96,128 \
  --cache warm --graph-calls 32 --csv-out /tmp/rmsnorm.csv
./build/bench/ninfer_benches ninfer_rmsnorm_bench --kind hidden27 --tokens 128 --profile
```

## GDN control-projection Op benchmark

`ninfer_gdn_gating_proj_bench` measures the complete public `gdn_norm_gating_proj` (`--op norm`,
default) or `gdn_gating_proj` (`--op control`). `--geometry 27b` uses D5120/H48 and defaults to the
Qwen3.8 contiguous BF16 `[96,5120]` parent; `--weights split` measures the two-weight form.
`--geometry 35b` uses the D2048/H32 parent. All numerical inputs are nonuniform represented values.

The benchmark reports eager/Graph latency, graph call/node counts, and the public point workspace
query against its measured peak. Cold runs flush 256 MiB before each call. For short warm Ops,
`--graph-calls 16` captures consecutive calls and normalizes times per Op; it requires Graph/warm.
`--profile` brackets one selected workload with CUDA profiler APIs. Production owns all dispatch.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_gdn_gating_proj_bench \
  --geometry 27b --op norm --weights parent --tokens 1,2,4,8,9,16,32,64,128 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_gdn_gating_proj_bench \
  --geometry 27b --op norm --tokens 1,2,4,8,9,16,32,64,128 \
  --execution graph --cache warm --graph-calls 16 --csv-out /tmp/gdn-norm-warm.csv
./build/bench/ninfer_benches ninfer_gdn_gating_proj_bench \
  --geometry 35b --op norm --tokens 16 --execution graph --cache cold --profile
```

## Dynamic grouped-convolution prepare Op benchmark

`ninfer_dynamic_grouped_conv_prepare_bench` measures the complete BF16
`rmsnorm_dynamic_grouped_conv_prepare` contract at every registered `B=1..8`. Each timed call
includes RMSNorm, the `[1280,5120]` coefficient projection, the input-side two-tap grouped
convolution, and both public output writes. Every sample follows a 256 MiB L2 eviction; the report
contains complete-Op latency, useful coefficient-projection TFLOP/s, and exact workspace capacity.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_dynamic_grouped_conv_prepare_bench --warmup 10 --repeat 80
```

## Gated DeltaNet Op benchmark

`ninfer_gated_delta_net_bench` measures the BF16 Gated DeltaNet contract with state/head dimension
128, production Q/K normalization, and any positive, divisible `value_heads >= qk_heads` mapping.
Running/chunked modes use batch 1; batch-update mode accepts exact `B=1..8` at `T=1`. Every
measurement is a CUDA Graph replay preceded by a 256 MiB L2 flush outside the timed interval.

`--running` measures the public running-state entry and uses its workspace capacity query. The
current prefill dispatcher uses recurrence below 16 tokens and a two-kernel chunked route at
larger extents. The chunked route prepares 16-token packets and combines recurrence with output;
its final packet is padded inside the kernels. `--batch-update` measures the public selected-slot
update at `T=1`, with `B=1..8`; `--qk-norm composed` retains the B=1 two-L2Norm comparison.

`--chunked-only` measures the chunked route with pre-normalized BF16 Q/K, independently of decode
and ReplaySSM. Adding `--breakdown` to it reports isolated `chunked.prepare_wy_wu`,
`chunked.state_passing` and `chunked.output` timings using the same production launchers and
workspace layout.

`stage_share_pct` partitions the sum of isolated-stage medians. Each isolated stage receives its own
cold-L2 flush, so `relative_to_e2e_pct` is informative but is not an additive partition of the
pipeline latency.

`logical_bytes` and `logical_gbps` count each contract-visible tensor and state transfer once.
`tensor_io_request_bytes` and `tensor_io_request_gbps` count CTA tensor I/O requests, including
repeated Q/K reads in prepare and repeated packet reads across recurrence value tiles. The
workspace holds BF16 Q/K shared by each Q/K head group and FP32 control packets per value head;
`workspace_request_bytes` isolates their producer/consumer traffic and any composed normalization
intermediates. These deterministic byte counts describe requests, not physical DRAM traffic;
physical DRAM/L2 sectors and cache reuse still require NCU.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_gated_delta_net_bench \
  --running --value-heads 32 --sweep --warmup 20 --repeat 100 --csv
./build/bench/ninfer_benches ninfer_gated_delta_net_bench \
  --batch-update --value-heads 32 --batch 8 --qk-norm fused --warmup 20 --repeat 100 --csv
./build/bench/ninfer_benches ninfer_gated_delta_net_bench \
  --chunked-only --value-heads 32 --tokens 1024 --breakdown \
  --warmup 20 --repeat 100
```

## GDN input-projection Op benchmark

`ninfer_gdn_input_proj_bench` measures all registered public `gdn_input_proj` forms: the 27B
Q4/Q5 two-parent projection, the 35B Q8 single-parent projection, and the 27B NVFP4 or row-scaled
FP8 single-parent projection under its admitted policies. Every timed and profiled point is exactly
one public Op call. Single-parent workspace is queried and allocated through the public capacity
entry before timing; the benchmark has no private launchers, route controls, or candidate mode.

Cold cache is the primary model-layer condition. Reported logical traffic counts encoded weights
once, BF16 input once, and QKV/Z outputs once. FLOPs describe the complete registered projection.
The benchmark reports caller policy rather than inferring a private activation-compute route.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_gdn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 5 --repeat 30 \
  --csv-out profiles/bench/gdn_input_proj.csv
./build/bench/ninfer_benches ninfer_gdn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 --cache cold --profile
./build/bench/ninfer_benches ninfer_gdn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1,2,3,4,5,6,7,8 --cache cold
```

## GDN input projection/convolution Snapshot/Record Op benchmark

`ninfer_gdn_input_proj_conv_snapshot_bench` measures the public Qwen3.6/Qwen3.8 Q4/Q5, NVFP4,
row-scaled FP8, and Q8 `gdn_input_proj_conv_snapshot` / `gdn_input_proj_conv_record` forms for exact
`B=1..8`. The timed body is exactly one complete public Op call; the benchmark does not include
private launchers, candidate selection, duplicated compositions, or route labels. Its default
`T=1..6` sweep is the production MTP verification interval; Record begins at `T=2`.
`--form snapshot|record|both` selects the semantic form. NVFP4 accepts public `a16`/`a4`, while FP8
accepts `a16`/`a8`; the reported profile names caller policy, not a private resolved route.

CUDA Graph replay is the default execution mode. The graph contains external timing event nodes
around the complete Op body, while L2 eviction stays outside the timed interval. Cold-cache results
model successive model layers with distinct weights and are the authoritative comparison; warm
results make launch and cache effects visible. The initial state occupies a slot disjoint from all
published snapshot slots, so repeated replay does not introduce a benchmark-only state reset.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format q4q5 --sweep 1:6 --execution graph --cache both \
  --warmup 10 --repeat 100 \
  --csv-out profiles/bench/gdn_input_proj_conv_snapshot.csv
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format q4q5 --form record --tokens 8 --batch 2 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --nvfp4-policy a4 --sweep 1:17 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format q8 --tokens 16 --batch 8 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --tokens 6 --batch 3 --valid-columns 6,3,1 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_benches ninfer_gdn_input_proj_conv_snapshot_bench \
  --format fp8 --fp8-policy a8 --form both --batch 1 --sweep 1:16 \
  --execution both --cache both --warmup 5 --repeat 30
```

`--execution eager|both` is available only to attribute launch behavior; it calls the same public
Op with the same operands and workspace.
