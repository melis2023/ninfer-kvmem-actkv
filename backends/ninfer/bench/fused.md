# Fused operations

Measure SwiGLU, linear addition, pointwise and convolution operations.

[Return to Benchmarks](https://iamwavecut.github.io/ninfer-all/bench/)

## Q8 LinearSwiGLU Op benchmark

`ninfer_q8_linear_swiglu_bench` measures the public Q8 LinearSwiGLU profiles:
`--problem companion` is `[12288,2048] -> [6144,T]`; `--problem dflash2` is
`[34816,5120] -> [17408,T]`. Every timed call uses production dispatch and writes only the fused
output. Workspace is queried for the requested interval before timing. Private candidate forcing
and the former composed control are removed from this retained tool.

`--execution eager` (default) times the complete public call; `--execution graph` captures that
call and times one replay. Every sample follows a 256 MiB L2 flush. CSV records execution mode,
workspace, and Graph node count; the header records GPU and CUDA runtime. Reported work rates use
the logical weight/input/output bytes and the two projections' mathematical FLOPs. `--profile`
warms up and flushes before enabling CUDA profiling for exactly one complete Op call.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_q8_linear_swiglu_bench \
  --problem dflash2 --t-sweep 1,8,16,32,40,41,51,52,63,64,65,80,81,88,89,96,97,128,1024 \
  --execution graph --warmup 8 --repeat 60 \
  --csv-out profiles/bench/q8_linear_swiglu.csv
./build/bench/ninfer_benches ninfer_q8_linear_swiglu_bench \
  --problem dflash2 --profile --t-sweep 128
```

## Q4 LinearSwiGLU Op benchmark

`ninfer_q4_linear_swiglu_bench` measures the public Q4 `[34816,5120] -> [17408,T]` profile and
queries workspace capacity for the requested aggregate interval.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_q4_linear_swiglu_bench \
  --t-sweep 1,2,4,8,16,24,32,40,48 --warmup 10 --repeat 50
```

## NVFP4 LinearSwiGLU Op benchmark

`ninfer_nvfp4_linear_swiglu_bench` measures the public NVFP4
`[34816,5120] -> [17408,T]` profile. The A4 sweep includes both fused route seams and the
larger materialized/TMA paths.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_nvfp4_linear_swiglu_bench \
  --policy a4 --t-sweep 5,48,49,56,64,65,96,97,128,256,1024 \
  --warmup 10 --repeat 50
```

## FP8 LinearSwiGLU Op benchmark

`ninfer_fp8_linear_swiglu_bench` measures the public row-scaled FP8 `[34816,5120] ->
[17408,T]` profile. `--policy a8` measures the production resolver, including caller-owned
activation workspace and the fused SwiGLU output; `--policy a16` measures the public A16 form.
The Tensor Core percentage uses the RTX 5090 dense FP8/FP32-accumulate reference of 419 TFLOP/s
only for extents that the production resolver sends to A8.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_fp8_linear_swiglu_bench \
  --policy a8 \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,40,48,1024 \
  --warmup 5 --repeat 30
```

## Q5 LinearAdd Op benchmark

`ninfer_q5_linear_add_bench` measures the public Q5 `[5120,6144]` and `[5120,17408]`
LinearAdd profiles. Every cold-cache sample is one production-dispatched public call, with the
workspace capacity queried for the requested interval.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_q5_linear_add_bench \
  --k 6144 --t-sweep 1,2,4,8,16,24,32,48,49,56,64,192,193 --warmup 10 --repeat 50
./build/bench/ninfer_benches ninfer_q5_linear_add_bench \
  --k 17408 --t-sweep 1,2,4,8,16,24,32,48,49,56,64,192,193 --warmup 10 --repeat 50
```

## BF16 LinearAdd Op benchmark

`ninfer_bf16_linear_add_bench` measures the contiguous BF16 `[5120,6144]` projection with its
in-place BF16 residual epilogue. Production uses decode at `T=1`, exact-small-T at `T=2..4`,
aggregate MMA through `T=48`, and the large-T MMA afterward.
Every sample is cold-cache. Effective bandwidth counts the weight once, the activation once, and
the residual read plus write; its `READ_%` and `TC_%` use the benchmark's explicit RTX 5090 BF16
references.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_bf16_linear_add_bench \
  --sweep 1:48:1 --route production --warmup 10 --repeat 50 \
  --csv-out profiles/bench/bf16_linear_add_t1_48.csv
./build/bench/ninfer_benches ninfer_bf16_linear_add_bench \
  --t-sweep 1024,1536,2048 --route production --warmup 10 --repeat 50
./build/bench/ninfer_benches ninfer_bf16_linear_add_bench \
  --t-sweep 1024 --route production --profile
```

## Q8 LinearAdd Op benchmark

`ninfer_q8_linear_add_bench` measures the Q8 `[2048,4096]` and `[2048,6144]` projections with their
BF16 residual epilogue. Production updates the residual in place and uses no workspace. Use
`--production-only` for public evidence; every cold-cache sample follows a 256 MiB L2 flush.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_q8_linear_add_bench \
  --k 4096 --production-only \
  --t-sweep 1,2,4,8,16,32,48,64,96,128 --warmup 10 --repeat 50
./build/bench/ninfer_benches ninfer_q8_linear_add_bench \
  --k 6144 --production-only \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,33,64,65,96,128,256,640,641,896,960,1024,1280,2048 \
  --warmup 10 --repeat 50 --csv-out profiles/bench/q8_linear_add.csv
./build/bench/ninfer_benches ninfer_q8_linear_add_bench \
  --production-only --t-sweep "$(seq -s, 1 2048)" \
  --warmup 3 --repeat 15 --csv-out profiles/bench/q8_linear_add_all_t.csv
./build/bench/ninfer_benches ninfer_q8_linear_add_bench \
  --profile --production-only --t-sweep 1024
```

## FP8 LinearAdd Op benchmark

`ninfer_fp8_linear_add_bench` measures the two public row-scaled FP8 LinearAdd registrations,
including activation quantization, caller-owned workspace, contraction, residual read, and final
in-place BF16 write. `--policy a8` follows the independent production resolver of the selected
semantic Op: `[5120,6144]` uses A16 below `T=22`, while `[5120,17408]` uses A16 below `T=25`; larger
extents use FP8/FP32-accumulate Tensor Core contraction. `TC_%` is reported only when that A8 route
actually executes, against the RTX 5090 419 TFLOP/s reference.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_fp8_linear_add_bench \
  --k 6144 --policy a8 --t-sweep 1,2,4,8,16,20,21,22,32,48,1024 \
  --warmup 5 --repeat 30
./build/bench/ninfer_benches ninfer_fp8_linear_add_bench \
  --k 17408 --policy a8 --t-sweep 1,2,4,8,16,24,25,32,48,1024 \
  --warmup 5 --repeat 30
```

## Pointwise Op benchmarks

`ninfer_benches ninfer_hyper_connection_bench` compares the public HC write/read composition
with `hyper_connection_write_read` at 4 streams, hidden 2560, lowrank 320 and
T=1/4/8/9/16/128/512. It covers BF16 and FP32 block outputs, reused operands and a 64 MiB L2
eviction. Each result reports 61 alternating baseline/candidate CUDA Graph samples, median,
p95 and graph node counts; restoring identical input stacks and inject weights is outside timing.
This measures the complete Op composition, not whole-model throughput.

`ninfer_benches ninfer_qsa_indexer_bench` measures the public indexer at
T=1/4/8/16/63/64/80/127/128/129/512/2048 and capacities 700/8192/32768. It records 33 CUDA Graph
samples, median and p95 with reused inputs and a 64 MiB L2 eviction, including query preparation
and top-512 selection. Below 64 tokens (80 on an A100) each token scores in CTAs of its own; from
there FP32 FMA tiles of 16 or 32 tokens score 64 blocks each, and an A100 runs tiles of TF32
high/residual MMA. Every route reads the FP32 pooled keys as stored. This is an Op measurement;
the selection oracle is `ninfer_qsa_indexer_test`.

The Section 5 benchmarks cover the complete Qwen3.6-35B pointwise matrix. Default invocation runs
all registered small, established, maximum-video, and maximum-image shapes. `--control` preserves
the selected kernel topology and payload while replacing the mathematical operation with minimal
bitwise work:

```bash
cmake --build build --parallel --target ninfer_benches

./build/bench/ninfer_benches ninfer_residual_add_bench [--patches P] [--control]
./build/bench/ninfer_benches ninfer_sigmoid_mul_bench \
  [--tokens T[,T...]] [--control | --candidate-block B]
./build/bench/ninfer_benches ninfer_position_bench \
  [--tokens T[,T...]] [--candidate-block B] [--cold-graph] [--warmup N] [--repeat N]
./build/bench/ninfer_benches ninfer_gelu_bench [--mode tanh|exact --columns C] [--control]
./build/bench/ninfer_benches ninfer_add_bias_bench [--d D --columns C] [--control]
```

Aligned registered shapes use 16-byte BF16 packs in the cache-sized regime. GELU and AddBias
select their BF16x2 streaming routes for larger Vision items; odd or unaligned repository-internal
test shapes exercise the scalar fallbacks.

## Causal conv1d SiLU Op benchmark

`ninfer_causal_conv1d_silu_bench` times one public entry per invocation. `--tokens` takes a list, so
a route decision comes from one process rather than a series of them. `--cache` defaults to warm;
pass `--cache cold` for the state route decisions are made in.

```bash
./build/bench/ninfer_benches ninfer_causal_conv1d_silu_bench --split --cache cold --channels 8192 --tokens 1,2,7,15,16,17,24,32,33,64,65
./build/bench/ninfer_benches ninfer_causal_conv1d_silu_bench --split --cache cold --channels 10240 --tokens 1024,4096,8192
```

`--split` selects the split-output entry. Its partition follows the channel extent, because those
are the row profiles the entry admits: `--channels 8192` gives (2048, 2048, 4096) and
`--channels 10240` gives (2048, 2048, 6144).

`--legacy-stage` times the stage the split entry replaced - one packed convolution into a `[C,T]`
plane followed by three `extract_bf16_columns` - so the two can be compared under one set of
timing conditions. It is a decision benchmark and is meant to be removed once that decision is
closed.

```bash
./build/bench/ninfer_benches ninfer_causal_conv1d_silu_bench --legacy-stage --split --cache cold --channels 8192 --tokens 1024,8192
```
