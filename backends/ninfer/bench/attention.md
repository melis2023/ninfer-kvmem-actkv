# Attention benchmarks

Measure attention, input projection, KV appends and masks.

[Return to Benchmarks](https://iamwavecut.github.io/ninfer-all/bench/)

## Softmax Attention Op benchmarks

The four Softmax Attention executables share one harness rule: fixture setup, public workspace
capacity queries, L2 conditioning, graph capture, and synchronization stay outside the timed
interval. An eager interval contains one public Op call; a captured graph contains that same one
public call. `--profile` likewise brackets one complete public call and requires one exact semantic
point. There are no private headers, launchers, route labels, candidate controls, tile sizes, split
counts, or kernel-name filters in these benchmarks.

`ninfer_causal_softmax_attention_bench` measures the two public causal-cache entries:
append-and-attend and cached-only. It covers the registered D256 H24/KV4 and H16/KV2 geometries
with BF16, INT8-G64, FP8-E4M3FN-row256, NVFP4-G16, and K8V4 KV storage. Production dispatch
receives the caller-visible execution envelope and owns all decode, prompt, Small-T, and split-KV
choices. `all` emits every storage mode as an independent row.

Append-and-attend accepts `--batch 1,2,4,8`; each ordinary `--context L` point gives every row the
same context and all `W` columns are valid. One exact mixed profile uses `--row-contexts`,
`--valid-columns`, and `--table-rows`, each with exactly `B` entries. Cached-only remains B=1.
The timed call consumes the whole batch once; metadata copies and graph capture remain outside the
interval. Uniform full-width profiles use the dense public contract; exact partial profiles use
device-resident valid extents. Q/K/V contain nonuniform finite values; initial cache rows are encoded
by the public KV append Op before timing. Reported useful bytes/FLOPs sum only valid row work.
`graph_nodes` counts the complete capture. `workspace_bytes` is the per-Op public capacity query
and `workspace_peak_bytes` is the observed peak; the arena is empty after each call. For short warm
Ops, `--execution graph --cache warm --graph-calls 32` captures 32 consecutive calls to reduce CPU
submission gaps. Reported times are normalized per Op, and the CSV records `graph_calls`. Repeated
append calls overwrite the same positions with identical values; this is a warm Op measurement,
not 32 speculative rounds. Cold measurements require one call per graph.

`--envelope-max N` uses a fixed `[1,N]` execution envelope while actual contexts vary; N must
cover every visible row. The default uses the exact visible length. CSV rows record both bounds,
so broad Graph-envelope measurements can be distinguished from exact-length measurements.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry both --geometry all --kv-dtype all --batch 1 \
  --tokens 1,2,4,6,8,12,16 --context 0,128,2048,8192 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype int8 \
  --batch 3 --tokens 6 --row-contexts 127,2047,63 \
  --valid-columns 6,3,0 --table-rows 2,0,1 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 16 --context 8192 --execution graph --cache cold --profile
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry append --geometry all --kv-dtype fp8 --batch 1 \
  --tokens 1 --context 16384 --mapping fragmented \
  --execution graph --cache cold --warmup 100 --repeat 201
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry append --geometry all --kv-dtype fp8 --batch 1 \
  --tokens 1024 --context 16384 --mapping fragmented \
  --execution eager --cache cold --warmup 10 --repeat 61
```

The report exposes separate QK/PV logical FLOPs, their full-public-Op-equivalent TFLOP/s,
`key_vector_bytes`/`value_vector_bytes`, and `physical_cache_bytes`. Persistent K+V bytes per D256
vector are 516 for FP8, 288 for NVFP4, and 402 for K8V4 (258-byte K plus 144-byte V).
`unique_kv_bytes` counts each visible persistent KV vector once; `unique_kv_gbps` divides it by
complete Op latency. Payload rates exclude repeated reads and do not measure DRAM bandwidth.
Logical FLOPs do not model private operand conversion, padding, or additional quantization work;
the benchmark therefore does not infer Tensor Core utilization from a storage-format label.

`ninfer_context_softmax_attention_bench` measures the public read-only context-plus-query contract
at Q32/KV8/D128 with BF16 context storage. `T` is a complete non-causal query block and `L` is its
external context length.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_context_softmax_attention_bench \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 0,2048,8192,32768,131072,196608,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`ninfer_sliding_window_attention_bench` measures the public Q32/KV8/D128 symmetric sliding-window
contract over a 2048- or 4096-slot cyclic BF16-K/FP16-V cache and a complete non-causal query
block with nonzero represented K/V values. It reports the production route, key tile, split capacity,
merge warp count, Graph node count, workspace, and exact batch shape. `--envelope-max N` holds the
Graph resource envelope fixed while the actual context varies. `--graph-calls 32 --execution graph`
measures 32 public calls in one Graph and reports latency per call; this removes host submission
gaps from short warm-cache measurements. For a cold bundle, L2 is flushed once before the bundle,
so only its first call starts cold. Profiling uses one public call (`--graph-calls 1`).

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_sliding_window_attention_bench \
  --window 2048 --tokens 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --batches 1,2,3,4,5,6,7,8 \
  --context 64,96,97,128,2047,2048,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_sliding_window_attention_bench \
  --window 4096 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1 \
  --context 0,32,64,96,128,4095,4096,8192,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`ninfer_packed_softmax_attention_bench` measures both public dense Attention overloads: a uniform
plain-segment entry and a packed entry driven by cumulative segment lengths. Equal-length inputs
can compare both public entries; nonuniform inputs select only `packed`.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_packed_softmax_attention_bench \
  --entry both --segments 16 --length 256 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_packed_softmax_attention_bench \
  --entry packed --segment-lengths 128,256,384,512 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

The bandwidth and FLOP fields are semantic useful-work models. They do not infer private scratch
traffic, launch decomposition, or selected implementation from kernel names; physical traffic and
instruction utilization require a profiler capture of the complete public call.

## KV cache append Op benchmark

`ninfer_kv_cache_append_bench` unifies the two public append contracts without combining them in
one timed body. `--mode full` calls full D256 KV publication for KV4/KV2 and BF16, INT8-G64,
FP8-E4M3FN-row256, NVFP4-G16, or K8V4 caches. Its report keeps key/value vector bytes separate for
asymmetric storage profiles. `--mode prefix` calls device-count prefix publication for BF16
D128/KV8 paged caches or cyclic caches with `--cyclic-capacity 2048|4096`. `T` is the physical input
width and `C` is the actual device commit count. `--max-count N` selects the host envelope upper
bound (default T), independently of C. Each default measurement contains one public call;
`--graph-calls 32 --execution graph --cache warm` captures 32 calls and reports latency per call,
with the total Graph node count. A cold bundle flushes L2 only before its first call. Profiling
uses one public call.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_kv_cache_append_bench \
  --mode full --full-geometry all --kv-dtype all --tokens 1,2,4,8,16 \
  --context 128 --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_benches ninfer_kv_cache_append_bench \
  --mode prefix --tokens 1,2,4,8,16 --counts 0,1,2,4,8,16 \
  --layout all --execution graph --cache cold --warmup 10 --repeat 61
```

Prefix useful traffic is 8192 bytes per committed token, multiplied by the batch size. `C=0`
with a positive envelope still exercises device count handling and reports zero useful bytes.
`--max-count 0 --counts 0` produces no kernels and reports zero GPU time.

## Ragged-prefix preparation Op benchmark

`ninfer_prepare_ragged_prefix_bench` measures the complete public gather/zero-fill operation,
including positions and counts. D=25600 is the DFlash2 feature vector; D=16384 covers existing
DFlash. `--counts full|one|ragged|zero` controls actual per-request prefixes. Zero prefixes still
write the full output tail and metadata. Each ordinary call has one kernel and zero scratch.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_prepare_ragged_prefix_bench \
  --rows 25600 --widths 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1,2,3,4,5,6,7,8 --counts ragged --execution graph --cache cold
./build/bench/ninfer_benches ninfer_prepare_ragged_prefix_bench \
  --widths 1,8,16 --batches 1,8 --counts full --cache warm --graph-calls 32
```

CSV includes actual live columns, total Graph nodes, call count, scratch, logical useful bytes,
and per-call median/min/p95. Cold mode flushes 256 MiB before the timed interval; a bundle flushes
only before its first call. `--profile` captures one selected public call and requires one shape.

## Masked-block preparation Op benchmark

`ninfer_prepare_masked_block_bench` measures the public exact I32 anchor/mask transform for every
registered `B=2..16`. Eager and graph modes call the same public contract; cold mode performs the
256 MiB L2 eviction before the timed interval.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_prepare_masked_block_bench \
  --block-sizes 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --execution graph --cache both --warmup 20 --repeat 101
./build/bench/ninfer_benches ninfer_prepare_masked_block_bench \
  --block-sizes 16 --execution graph --cache cold --profile
```

Useful traffic is `(2+2B)*4` bytes: two device scalar reads and two complete I32 output writes.

## Attention input-projection Op benchmark

`ninfer_attn_input_proj_bench` measures every registered public `attn_input_proj()` weight/shape
contract: the 27B two-parent Q4/Q5 projection; the 35B Q8 Q/K/gate/V and companion Q/K/V
projections; the DFlash2 Q8 `[6144,5120]` Q/K/V projection; and the 27B BF16, NVFP4, and FP8
single-parent Q/K/gate/V projections. Fixture packing and public workspace capacity queries happen
before timing. Every sample and profiler range contains exactly one public Op call, so production
owns format-specific dispatch and launch decomposition.
`--execution eager` (default) times the public call; `--execution graph` captures that call and
times one replay. Profiling follows the same selection. CSV and terminal rows identify execution
mode and captured node count; the terminal header records the GPU and CUDA runtime. Cold samples
flush 256 MiB before the complete Op; warm samples reuse the same buffers.

Q4/Q5 and FP8 target fixtures initialize nonuniform valid signed codes, stored scales and BF16
activations. `workspace_bytes` is the exact query for the displayed T, `workspace_peak_bytes` is
the arena peak observed during the public call/capture, and `workspace_capacity_bytes` is the
allocation reserved for the entire requested sweep. Logical GB/s counts semantic tensor/weight
bytes; it is not a measured DRAM utilization percentage.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_attn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 10 --repeat 50 \
  --csv-out profiles/bench/attn_input_proj.csv
./build/bench/ninfer_benches ninfer_attn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 \
  --cache cold --warmup 10 --profile
./build/bench/ninfer_benches ninfer_attn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1,5,32,64,65,96,128 \
  --cache cold --warmup 10 --repeat 50
./build/bench/ninfer_benches ninfer_attn_input_proj_bench \
  --format q8-dflash2-qkv --tokens 8,16,32,53,54,64,65,96,128,1024 \
  --execution graph --cache cold --warmup 10 --repeat 50
```

The stateful GDN projection/convolution/snapshot contract remains in its own public Op benchmark;
it is not a mode of Attention input projection. End-to-end target measurement uses `ninfer_bench`.
