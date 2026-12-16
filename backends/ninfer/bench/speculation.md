# Speculation benchmarks

Measure verification, draft rounds and token decisions.

[Return to Benchmarks](https://iamwavecut.github.io/ninfer-all/bench/)

## 35B sparse-MoE dFlash benchmark

`ninfer_sparse_moe_bench` measures the complete routed-plus-shared post-mixer Op for the 35B Text
Q4+Q5/Q6 profiles and the MTP Q8+Q8 profile. The default `--candidate auto` uses the public
workspace query and `ninfer::ops::sparse_moe()`; production dispatch owns its route and schedule.
An explicit `--candidate` (`decode`, `small-t` for T=2..46, `prefill`, `prefill-narrow`,
`prefill-wide`) runs the internal laboratory path with the same validation and complete Op, so a
device profile's `sparse_moe/*` bands ([device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)) can be chosen
by measurement. The two forced tile widths bypass the adaptive prefill dispatch; NVFP4 has one
prefill tile. `ninfer_sparse_moe_test --candidates-only` holds the candidates a profile may name to
the FP64 oracle.

CUDA Graph replay is the default and authoritative execution mode. The benchmark eagerly
materializes the public call, captures it with stable tensor and workspace addresses, instantiates
the graph, and primes one replay before configured warmup. Timing-enabled external event nodes
surround the captured public call, so `graph_replay` reports the complete device-side SparseMoe
body while excluding fixture reset, L2 eviction, graph capture/instantiation/prime, host launch,
and host synchronization. `eager` uses the same public-call lambda and is only a comparison mode.

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_sparse_moe_bench \
  --codec q4-q5 --tokens 1 --execution graph --cache both \
  --distribution trace-like --warmup 20 --repeat 200
./build/bench/ninfer_benches ninfer_sparse_moe_bench \
  --codec q4-q5 --sweep 1:128:1 --execution graph --cache cold \
  --distribution trace-like --warmup 5 --repeat 50 \
  --csv-out profiles/bench/sparse_moe_public_graph.csv
```

Each cold sample flushes 256 MiB before the timed interval. `trace-like` is the primary
single-sequence verification distribution; `independent` and `same` bound zero and complete expert
overlap. `--execution eager|graph|both` and `--cache cold|warm|both` change only the harness around
the same selected call. The CSV `timed_scope` is `full_sparse_moe_device_body`, and its `candidate`
column records the requested route. These are Op measurements, not Engine speedups.

`unique_weight_gbps` counts the router, shared weights, and each selected expert's encoded weights
once, so it is a distribution-aware useful-traffic lower bound rather than measured DRAM traffic.
Its peak percentage uses the device's theoretical DDR bandwidth. `logical_tflops` counts the
router plus eight routed and one shared gate/up and down matrix products.

## Q8 context K/V LinearPair benchmark

`ninfer_linear_pair_bench` measures one public `linear_pair()` call over exact adjacent Q8
`[1024,K]` K/V row views of a `[6144,K]` QKV parent, for the registered `K=2048` and `K=5120`
geometries. It uses cold-cache eager execution or CUDA Graph replay, accepts an arbitrary token
list or sweep, and reports route-neutral effective bandwidth, logical FLOP/s, and calculated T=1
linear extrapolation.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_linear_pair_bench \
  --k 2048 --sweep 1:128:1 --execution graph --warmup 5 --repeat 30
./build/bench/ninfer_benches ninfer_linear_pair_bench \
  --k 5120 --tokens 8,16,24,32,40,48,56,64 --execution graph --warmup 5 --repeat 30
./build/bench/ninfer_benches ninfer_linear_pair_bench \
  --k 5120 --tokens 128,1024,2048 --execution eager --warmup 5 --repeat 30
```

## Five-layer context K/V materialization benchmark

`ninfer_context_kv_materialize_bench` measures the complete capacity-2048 DFlash2 context-cache
state transition over `W=1..16,B=1..8` and single-request prefill `W=1..2048`. It calls the public
Op with five independent `[6144,5120]` QKV-parent K/V row views and caller-owned workspace.
CSV rows report physical geometry, count envelope, whole-Op latency, Graph nodes, and the public
workspace bound and actual arena peak. Every timed sample follows a 256 MiB cache flush; setup and input transfers are
outside the measurement. Zero-count rows verify an empty Graph and report latency as `nan`
(not applicable). `--counts full|one|ragged|zero` selects the device prefixes and their host
envelope. Widths above 16 are measured only for B=1. These are Op measurements, not Engine results.

```bash
cmake --build build -j --target ninfer_benches
./build/bench/ninfer_benches ninfer_context_kv_materialize_bench \
  --widths 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1,2,3,4,5,6,7,8 --counts full --execution graph --warmup 8 --repeat 60
./build/bench/ninfer_benches ninfer_context_kv_materialize_bench \
  --widths 8,16,128,2048 --batches 1,8 --counts one --warmup 8 --repeat 60
./build/bench/ninfer_benches ninfer_context_kv_materialize_bench \
  --widths 17,85,86,128,512,1024,2048 --batches 1 --warmup 8 --repeat 60
```

## MTP exact-transform benchmark

`ninfer_mtp_pack_bench` calls the public bit-exact pack or attention-split Op once per point:

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_mtp_pack_bench --op pack --d 5120 --tokens 1,2,3,4,5,6,48
./build/bench/ninfer_benches ninfer_mtp_pack_bench --op split --tokens 1,2,3,4,5,6,48
```

## Model MTP round benchmark

`ninfer_qwen3_5_mtp_round_bench` measures the native MTP proposal and verification round. It
constructs the same v3 ModelInstance used by Engine, prepares a fixed token seed, and drives the
production Program's decode/commit schedule. It reports round latency and licensed-token counts:

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_qwen3_5_mtp_round_bench \
  --artifact out/qwen3_6_27b.ninfer
```

## 35B complete DFlash round benchmark

`ninfer_qwen3_5_dflash_round_bench` drives the production Program through consecutive
steady DFlash rounds. A measured round includes the previous confirmed feature-to-context append,
the six-layer proposal, target verify/accept, and host publication. It reports GPU and wall latency,
real acceptance, per-position acceptance, mean licensed length, and published tokens/s:

```bash
cmake --build build --parallel \
  --target ninfer_benches
./build/bench/ninfer_benches ninfer_qwen3_5_dflash_round_bench \
  --artifact out/qwen3_6_35b_a3b.ninfer \
  --context 4096 --draft-tokens 15 --proposal-head optimized
```

Run separate invocations for `K=1..15`, `full|optimized`, representative contexts, and
`--no-cuda-graph`. This complete-round benchmark measures the DFlash model's actual greedy
acceptance. Transaction correctness is covered by the state and Engine tests.

## Token-decision Op benchmarks

The G1 benchmark calls public `argmax` for the Qwen3.6-35B full physical vocabulary with 248077
valid rows through `C=128`, and for the 131072-row shortlist through `C=120`. With no arguments it
covers every B=1 full-vocabulary width, both T1 routes, and both aggregate maxima:

```bash
cmake --build build --parallel --target ninfer_benches
./build/bench/ninfer_benches ninfer_argmax_bench
./build/bench/ninfer_benches ninfer_argmax_bench --shape full --cols 128
./build/bench/ninfer_benches ninfer_argmax_bench --shape shortlist --cols 120
```

The G2/G3/G4 benchmark uses physical rows 248320 and valid token domain 248077. G2 covers optional
occurrence counts and batched sampling at `B=1,2,4,8`; G3 covers MTP windows under coupled
verification (`K=1..5` in the default matrix; `--mtp-k` accepts up to 15).
With no arguments it runs the G2/G3 greedy/stochastic matrix. G4 covers DFlash2 sparse-q acceptance
with `K=1..15`, 16 proposal candidates, `P=0..K`, and `B=1..8`. `--drafts` defaults to the
checkpoint recommendation of seven; the default extent is the selected K.

G4 reports the raw-greedy/general route, Graph node count, caller workspace, and whole-Op timings.
A 256 MiB flush precedes each timed Graph; setup and input transfers are outside the measurement.
`--graph-calls N` bundles N calls and reports time divided by N, so later calls reuse cache.
`--mixed` cycles raw greedy, penalty-bearing greedy, and stochastic requests; `--general` selects
the conservative general envelope even for greedy inputs. `--reject-at J` changes one proposal to
exercise rejection; `--extent 0` checks the bonus-only case. These DFlash2 measurements do not
measure Engine inference.

```bash
./build/bench/ninfer_benches ninfer_sampling_select_bench --matrix
./build/bench/ninfer_benches ninfer_sampling_select_bench --sample --batch 8 --mode stochastic --top-k 20
./build/bench/ninfer_benches ninfer_sampling_select_bench --mtp --mode stochastic --mtp-k 5 --top-k 20
./build/bench/ninfer_benches ninfer_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode greedy --graph-calls 32 --warmup 8 --repeat 60
./build/bench/ninfer_benches ninfer_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode stochastic --top-k 20 --warmup 8 --repeat 60
./build/bench/ninfer_benches ninfer_sampling_select_bench \
  --dflash2 --drafts 7 --batch 8 --mode stochastic --mixed --extent 3
./build/bench/ninfer_benches ninfer_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode stochastic --no-counts --reject-at 7
```

## 35B dFlash causal Attention qualification

The public causal benchmark covers exact verify widths `W=1..16`, both KV codecs, and the
append-and-attend and already-cached entries for the D256 H16/KV2 geometry. Batched target
qualification uses the append entry:

```bash
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype bf16 \
  --batch 1,2,4,8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
./build/bench/ninfer_benches ninfer_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
```

The former `attention_layer` executable composed multiple implementation-level stages and exposed
private route controls, so it is not retained as a public Op benchmark. Complete mixer and target
effects are measured through the public Engine benchmark or the target round benchmarks.
