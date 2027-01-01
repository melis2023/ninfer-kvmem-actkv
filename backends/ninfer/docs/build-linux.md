# Build NInfer-all on Linux

For a ready-to-run build, [install the Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html).
Check the [GPU targets](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) before selecting a toolchain.

This guide runs NInfer on Linux from the published container image, or builds it natively.
Set `CMAKE_CUDA_ARCHITECTURES` to one target or a
[semicolon-separated list of compatible targets](#cards-of-several-architectures-in-one-pipeline).

| value | GPUs | toolkit |
|---|---|---|
| `86` (the default) | RTX 30 series; an `86` build also runs on the RTX 40 series | CUDA 12.8 or newer |
| `89` | RTX 40 series only | CUDA 12.8 or newer |
| `120a` | RTX 50 series and RTX PRO 6000 Blackwell | CUDA 13.1 or newer except 13.2.0 and 13.2.1 ([CUDA toolkits](#cuda-toolkits)) |
| `80` | A100 class (GA100) | CUDA 12.8 or newer |
| `70` | Tesla V100 (Volta) | CUDA 12.8 or 12.9 (CUDA 13 no longer compiles `sm_70`) |
| `60`, `61` | Tesla P100 (`60`), GTX 10 series / TITAN X / Tesla P40 / Quadro P-series (`61`) | CUDA 12.8 or 12.9 (CUDA 13 no longer compiles `sm_60`/`sm_61`) |
| `75` | TITAN RTX and RTX 20 series (Turing), through the [Turing tier](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#turing-tier-75) | CUDA 12.8 or newer |

An `89` or `120a` build does not run on an RTX 3090, only a `60`/`61` build runs on Pascal, only a
`70` build runs on a V100, and only a `75` build on a Turing card. See
[Pascal](#pascal-sm_60-sm_61), [Turing](#turing-sm_75) and [Tesla V100](#tesla-v100-sm_70) for
what those builds change.

## CUDA toolkits

Configure refuses the CUDA releases that are known to compile NInfer's kernels wrong for a target:

- `120a` with CUDA 12.8 or 12.9. With 12.8 the PLE convolution reads an address it never computed;
  with 12.9 the NVFP4 small-T attention kernels read wild addresses (both on an RTX 5090).
- `120a` with CUDA 13.2.0 or 13.2.1 (nvcc 13.2.51 and 13.2.78). Their `cicc` emits wrong PTX for
  ggml's IQ1_S, IQ2_S and IQ3_S integer tensor-core products (`ggml_mmq_iq1_s.cu`,
  `ggml_mmq_iq2_s.cu`, `ggml_mmq_iq3_s.cu`), so an artifact with IQ3_S tensors answers in gibberish
  ([#255](https://github.com/iamwavecut/ninfer-all/issues/255); llama.cpp sees the same,
  [ggml-org/llama.cpp#21255](https://github.com/ggml-org/llama.cpp/issues/21255)).

For `120a` prefer CUDA 13.3 or newer. Compilers before 13.2 lack the instructions that widen FP8 and
FP4 pairs on Blackwell, and the FP8 and NVFP4 kernels then widen them in software, to the same values.

The 13.2 finding was measured on 2026-11-08 with master e38464e9b. `ninfer_linear_gguf_test`
compares every GGUF format's products with an FP64 oracle. On an RTX 5060 Ti (driver 580.95.05)
the `120a` build of 13.2.0 fails IQ1_S, IQ2_S and IQ3_S at every tested width from 9 to 257
columns, and the builds of 13.1.2, 13.2.2, 13.3.1, 13.4.3 and 13.5.0 pass. The
`75`, `80`, `86` and `89` builds of 13.2.0 pass on an RTX 2080 Ti, A100 SXM4, RTX 3090 and RTX 4090,
so configure refuses 13.2.0 and 13.2.1 only for `120a`.

The Qwen3.8-27B GSQ-RCO IQ3_S artifact shows the same on the RTX 5060 Ti. It scores the first 40 KB
of `eval/corpora/perplexity-1m/data/wikitext/00.txt` (`ninfer-perplexity --context 2048 --disjoint
--kv-dtype bf16`). Each row of the table compiles the named unit with one release and links it into
the CUDA 13.4.3 build; the rest of that build stays as it is.

| release | nvcc | IQ3_S unit | IQ2_S unit | IQ2_XS unit | all three |
|---|---|---|---|---|---|
| 13.1.2 | 13.1.115 | 7.16141 | 7.16141 | 7.16141 | 7.16141 |
| 13.2.0 | 13.2.51 | 415,444 | 7.28361 | 7.16141 | 397,931 |
| 13.2.1 | 13.2.78 | 415,444 | 7.28361 | 7.16141 | 397,931 |
| 13.2.2 | 13.2.86 | 7.16141 | 7.16141 | 7.16141 | 7.16141 |
| 13.3.0, 13.3.1, 13.4.1, 13.4.3, 13.5.0 | 13.3.33 to 13.5.37 | 7.16141 | 7.16141 | 7.16141 | 7.16141 |
| 13.2.0 `cicc`, 13.4.3 `ptxas` | — | 415,444 | 7.28361 | 7.16141 | 397,931 |

A whole `120a` build with 13.2.0 scores 356,180 and answers a Chinese prompt asking for the digits of 1 + 1
with `hoto` and tabs until the token limit; the 13.4.3 build scores 7.16141 and answers `2`.
Whole `120a` builds with 13.1.2, 13.2.2, 13.3.1 and 13.5.0 score 7.16141 and answer `2`. The
13.4.3 build with the other 447 CUDA objects of the 13.2.0 build linked in also scores 7.16141, and
on an RTX 3090 (driver 595.84) the `86` builds of 13.2.0 and 13.4.3 both score 7.16584 and answer
`2`. The artifact has no IQ1_S tensors, so only the test shows that unit's failure.

The binaries print their toolkit beside the build id: `ninfer --version`, `ninfer-serve --version`
and the startup log line `build ...`, for example `(nvcc 13.4.92, 120a)`. Before using a CUDA
release that this section does not list, run CTest on the cards you build for;
`ninfer_linear_gguf_test` is the test that fails on 13.2.0.

## Container image

The release pipeline packages Debian 13 images from prebuilt Linux binaries:

- `ghcr.io/iamwavecut/ninfer-all:cuda12.9`: CUDA 12.9.2 with `60;61;70;75;80;86;89`, including Pascal and Volta.
- `ghcr.io/iamwavecut/ninfer-all:cuda13.4`: CUDA 13.4.3 with `75;80;86;89;120a`, including Blackwell.

Each image carries all listed architectures in one shared CUDA backend. Both support mixed-GPU pipelines
within their architecture set. Choose the variant for your GPUs and installed NVIDIA driver. The
images carry the driver application profile that runs NInfer on a GeForce card at its P0 memory
clock ([GeForce memory clocks](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#geforce-memory-clocks)); a native build installs it from
`scripts/nvidia-application-profile.json`.
The host also needs NVIDIA Container Toolkit. For a CUDA 13 host, first check GPU access:

```bash
docker run --rm --gpus all nvidia/cuda:13.4.3-base-ubuntu26.04 nvidia-smi
```

Download and serve the Qwen3.8 model with the measured `tuned` profile:

```bash
docker run --rm -v "$PWD/models:/models" ghcr.io/iamwavecut/ninfer-all:cuda13.4 download qwen38-27b
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" ghcr.io/iamwavecut/ninfer-all:cuda13.4 run qwen38-27b
```

The API is available at `http://127.0.0.1:8080/v1`. `docker build --build-arg ARCHS=86 -t ninfer .`
builds a separate Ubuntu image from source with the `sm_86` build alone; the [Docker guide](https://iamwavecut.github.io/ninfer-all/docs/docker.html)
covers the container's commands, volumes and compose file, and the [launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)
the command for each published artifact.

## Native Ubuntu 24.04 build

Install the CUDA Toolkit from NVIDIA (12.8 or newer; for `120a` 13.1 or newer except 13.2.0 and
13.2.1, see [CUDA toolkits](#cuda-toolkits)).
Then install the host compiler and build tools:

```bash
sudo apt-get update
sudo apt-get install --yes \
  build-essential gcc-13 g++-13 cmake ninja-build pkg-config \
  meson nasm zlib1g-dev libzstd-dev
```

The build compiles FFmpeg and dav1d (its AV1 decoder) from their release archives and links them
in, with only the decoders of the [media formats](https://iamwavecut.github.io/ninfer-all/docs/media.html#media-formats), and Mbed TLS, the TLS
library of [HTTPS media URLs](https://iamwavecut.github.io/ninfer-all/docs/media.html#trusted-certificates). Download the archives once; the
script checks their SHA-256 digests and keeps them in `third_party/media-sources`:

```bash
scripts/fetch-media-sources.sh
```

Select GCC 13 for host and CUDA compilation:

```bash
export CC=/usr/bin/gcc-13
export CXX=/usr/bin/g++-13
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDAHOSTCXX=/usr/bin/g++-13
```

Configure and build the Linux applications:

```bash
cmake -S . -B build-sm86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNINFER_BUILD_APPS=ON \
  -DBUILD_TESTING=OFF \
  -DNINFER_BUILD_BENCHMARKS=OFF

cmake --build build-sm86 --parallel 2
```

For another GPU family, set `CMAKE_CUDA_ARCHITECTURES` from the table above in a build directory
of its own. The build creates these applications:

```text
build-sm86/apps/ninfer
build-sm86/apps/ninfer-serve
build-sm86/apps/ninfer-calibrate
build-sm86/apps/ninfer-perplexity
build-sm86/apps/ninfer-ngram-profile
```

## Turing (sm_75)

A `75` build runs on the TITAN RTX and the RTX 20 series. The container image carries one; a native
build needs CUDA 12.8 or newer and `-DCMAKE_CUDA_ARCHITECTURES=75`:

```bash
cmake -S . -B build-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DNINFER_BUILD_APPS=ON

cmake --build build-sm75 --parallel
```

Turing's tensor cores multiply FP16 and INT8 but not BF16 or TF32, it has no `cp.async`, and a
block has 64 KiB of shared memory. A `75` build runs the kernels of the other targets with Turing
forms of those instructions and Turing shapes of the kernels that do not fit
([Turing tier](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#turing-tier-75)):

- Integer routes (the T2 ternary projections, A8 activations, INT8-family attention, GGUF `dp4a`
  and MMQ kernels) and FP16 routes run on the native tensor cores.
- BF16 products run on FP16 tensor cores for every output whose operands are FP16 values, and in
  FP32 for the others; no value is narrowed. BF16-cache attention multiplies Q, K and V as their
  FP16 roundings, and every attention PV product with BF16 values rounds the probabilities to
  FP16. The hyper-connection and router products of Qwen4 and Flash-Next over prompt chunks, and
  Mistral 5 Nano's projections over them, run in FP16 as on Volta ([below](#tesla-v100-sm_70)).
- Every model, KV format and drafter runs. The Linear routes come from the legacy table only, and
  `NINFER_LINEAR_ROUTES=unified` is refused.

Device route profiles of the TITAN RTX and the other Turing cards the
[card table](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#turing-75-build-75) marks are built in; other Turing parts run startup probes (see [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)). What runs and how fast is in the
[TITAN RTX measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/titan-rtx-2026-10.html).

## Cards of several architectures in one pipeline

`CMAKE_CUDA_ARCHITECTURES` may list several architectures. The binary then carries device code for
each, so a layer pipeline (`--devices`, `--stage-layers`) can span cards of different
architectures: for example a Tesla V100, a TITAN RTX and RTX 30 or 40 series cards with CUDA 12.8,
or a TITAN RTX, RTX 30 and 40 series cards and an RTX 50 series card with CUDA 13.1:

```bash
cmake -S . -B build-cu128-multi -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  "-DCMAKE_CUDA_ARCHITECTURES=70;75;80;86;89" \
  -DNINFER_BUILD_APPS=ON

cmake --build build-cu128-multi --parallel
```

- `70` needs CUDA 12.x and `120a` needs CUDA 13.1 or newer, so no build holds both.
- Each card runs the code of the newest listed architecture it can run, with the kernels, routes,
  route catalog and built-in device profile of its own single-architecture build
  ([code tiers](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#code-tiers)). On one card the binary gives the same
  tokens as that card's own build.
- Each card computes its own layers with its own arithmetic (for example, Turing attention rounds
  BF16 values and probabilities to FP16), so greedy output across a mixed pipeline may diverge from
  any one card's after some tokens.
- Compile time and binary size grow with the number of architectures.

A build of one architecture also pipelines cards of different compute capabilities when its code
runs on each of them, for example an `86` build across RTX 30 and RTX 40 series cards.

## Tesla V100 (sm_70)

A `70` build runs on Tesla V100 (16 or 32 GB). It needs CUDA 12.8 or 12.9: CUDA 13 no longer
compiles `sm_70`, and configure refuses that combination. Configure it like any other build, with
`-DCMAKE_CUDA_ARCHITECTURES=70` and the 12.x `nvcc`:

```bash
cmake -S . -B build-sm70 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DNINFER_BUILD_APPS=ON

cmake --build build-sm70 --parallel 2
```

Volta's tensor cores multiply FP16 only (`mma.m8n8k4`): there are no BF16 or integer tensor cores,
no `cp.async` and no `ldmatrix`. A `70` build therefore runs its own routes where they decide the
speed, and the kernels written for Ampere everywhere else, on emulated warp primitives
(`src/ops/common/sm70_emulation.cuh`), which are correct but slower:

- **Dense projections** of every native format (T2, Q2, Q4, Q5, Q6, Q8, BF16, FP8, NVFP4) up to 64
  columns: a lane decodes the weights of its row straight into FP16 tensor-core fragments, and a
  row-split group's FP32 products are scaled when the group ends. Up to eight columns read the BF16
  activations directly; wider calls convert them to FP16 once. From 65 columns
  (`NINFER_SM70_CUBLAS_MIN`) the weights are dequantized to FP16 32 MiB at a time and multiplied by
  cuBLAS with FP32 accumulation; a call of more than 8,192 columns (a Vision item's patches) passes
  over them 8,192 at a time.
- **T2 projections at one to eight columns** (decode, two requests, an MTP or DFlash2 verify round)
  take an integer route where the projection's policy admits integer activations, as the other
  targets' T2 A8 route does: the activations are quantized to int8 with one scale per 64 values,
  and `dp4a` multiplies them by the ternary codes, 10-35% faster than the tensor-core route. The
  MLP `gate_up` takes it only under `--mlp-a8-decode`, the flag that asks for an integer gate_up at
  these widths; on Volta that applies to a T2 `gate_up`, and a Q4 one, which has no integer route
  here, stays A16.
- **Weight layout**: the row-split projection weights of the text and MTP layers (T2, Q2, Q4, Q5,
  Q6) load in the panel layout, four rows' records of a group per 128-byte line, which the
  decode reads stream at a larger share of the card's bandwidth. A tensor-parallel rank's pieces
  of them take it too, each permuted after its upload, and its FP32 partial sums run the same
  Volta routes.
- **GGUF projections** keep NInfer's DP4A vector kernel up to eight columns and ggml's DP4A matrix
  kernel above (as llama.cpp does on Volta); GGUF dense projections from 65 columns take the cuBLAS
  route. The routed experts' matrix products (prompt chunks of Flash-Next, Gemma 4, Flint and
  DeepSeek, and Mistral 5 Nano's MXFP4 experts) run on the FP16 tensor cores instead of `dp4a`:
  each lane decodes its row's GGUF slices into FP16 fragments, and the activation is an FP16 plane
  with one power-of-two factor per column, which keeps BF16's range (`ggml_bridge_sm70.cuh`). Gemma 4 26B-A4B QAT on one Tesla V100-SXM2
  prefills a 9,705-token prompt at 3,422 tok/s against 2,499 with `dp4a` (+37%; 2026-10-27).
- **Attention** of every KV format runs on Volta's tensor cores with FP32 accumulation. Decode and
  verification use a Volta kernel that decodes each format's keys and values to FP16 as it loads
  them (32 dimensions of a quantized row a load), with the same fused append, splits and reducers
  as the other targets. Prompt attention gives a CTA 64 query rows of one KV head and decodes each
  32-key tile of the visible pages into shared memory once for all of them; it reads the pages
  where they are and needs no workspace.
- **Hyper-connections and routers** of Qwen4 and Flash-Next over prompt chunks, and Mistral 5
  Nano's projections over them: the BF16 matrices and activations are converted to FP16 in the
  call's workspace and multiplied by cuBLAS with FP32 accumulation. cuBLAS runs BF16 operands on
  this card without its tensor cores.
- **BF16 values beyond FP16's range.** Volta's tensor cores take FP16 operands, which saturate at
  +-65504. Where a BF16 activation of a dense projection, hyper-connection or router, or a query,
  key or value of attention over a BF16 cache, is beyond that (magnitude 2^16 or more), the
  conversion flags its 64-value chunk, column or key tile, and the product adds in FP32 what the
  saturation took: a projection adds the weights times the excess, and attention forms the tile's
  scores again from the BF16 values and adds the probabilities times the values' excess. Data
  within FP16's range takes the tensor-core paths unchanged. Values below FP16's normal range keep
  FP16's absolute precision (2^-25), and the queries of a quantized cache, which are rotated in
  FP16, still saturate.
- FP8 A8 and NVFP4 W4A4 activations are not available, as on `sm_86`; those weights run their A16
  routes.

On a 16 GB card the official Qwen3.8-27B artifact loads with `--embedding-q4 --lm-head-q4` (its
Q8 embedding and output head stored as Q4 while loading, 14.7 GiB of weights). What else fits is in
the [measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/tesla-v100-2026-10.html#models-on-a-16-gb-card).

The device route profiles of the V100 cards that the [card tables](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) mark are built in;
other V100 parts run startup probes (see [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)).

## Pascal (sm_60, sm_61)

A `61` build runs on consumer, workstation and data-center Pascal GPUs with native `dp4a`
(GTX 1080 Ti, GTX 1080, GTX 1070/1070 Ti, TITAN X/Xp, Quadro P4000/P5000/P6000, Tesla P40/P4).
A `60` build targets GP100 (Tesla P100, Quadro GP100), which has native FP16x2 arithmetic and no
`dp4a`. Both require CUDA 12.8 or 12.9: CUDA 13 removed `sm_60`/`sm_61` support, and configure
refuses that combination. Configure with `-DCMAKE_CUDA_ARCHITECTURES=61` (or `60`, or a multiarch
list such as `60;61;70;75;80;86;89` for heterogeneous pipelines with Volta/Turing/Ampere/Ada cards):

```bash
cmake -S . -B build-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DNINFER_BUILD_APPS=ON

cmake --build build-sm61 -j
```

Pascal has no tensor cores and a fixed 48 KiB per-block shared-memory limit (no >48 KiB dynamic
shared-memory opt-in), so a Pascal tier build runs dedicated FP32 SIMT routes where Volta uses
tensor cores or >48 KiB shared memory:

- **Dense projections** of every native format (T2, Q2, Q4, Q5, Q6, Q8, BF16, FP8, NVFP4) up to 64
  columns run in FP32 SIMT (`src/ops/linear/sm60/sm60_small.cu`) with zero workspace and no FP16
  saturation; from 65 columns (`NINFER_SM70_CUBLAS_MIN`) they dequantize into 32 MiB slabs and call
  `cublasGemmEx` with FP32 accumulation. T2 projections at 1–8 columns keep the `dp4a` integer route
  on `sm_61` (and software emulation on `sm_60`).
- **GGUF projections and FlashAttention**: `sm_61` keeps NInfer's native `dp4a` MMQ/MMVQ routes
  (rather than Volta's FP16 tensor-core GGUF paths). GGUF FlashAttention uses a native <=48 KiB FP32
  SIMT kernel (`src/ops/linear/gguf/ggml_fattn_pascal.cuh`) across all KV formats and head dimensions
  (`64..512`).
- **Causal-cache attention**: all 9 supported KV formats (`bf16`, `int8`, `rk8v4`, `rk4v4`,
  `rk4v4-e8`, `rk2v4-e8`, `fp8`, `nvfp4`, `k8v4`; `bf16p` is rejected) run on <=48 KiB FP32 SIMT
  prompt (26.1 KiB SMEM) and split-KV small-T (17.4–26.4 KiB SMEM) kernels under
  `src/ops/softmax_attention/dense/causal_cache/sm60/`, including `Partial=true` for
  `--tensor-attention positions`. The sealed formats (`sk4v4`, `sk4v2`, `sk2v2`) run the kernels of
  every other target.
- **Multi-GPU & heterogeneous rigs**: homogeneous multi-Pascal setups (`--devices`,
  `--tensor-parallel`, `--tensor-attention positions`) and heterogeneous Pascal +
  Volta/Turing/Ampere/Ada rigs share the `cuda12.9` multiarch build (`60;61;70;75;80;86;89`).
  Mixing Pascal (`sm_60`/`sm_61`, CUDA 12 only) with Blackwell (`sm_120a`, CUDA 13 only) in one
  process is refused by the launcher because no single CUDA toolkit compiles both targets.

The GTX 1070 (151 W), GTX 1080 (180 W), GTX 1080 Ti (250 W) and Tesla P40 (250 W) device route profiles
are built in; other Pascal cards run startup probes (see [device profiles](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html)).
`sm_61` is verified end-to-end on GTX 1080 Ti and 2× Tesla P40; `sm_60` (Tesla P100) is
compile-verified only because no `sm_60` host with a CUDA 12.8-compatible driver was available.

## Build options

Pass these options to CMake as `-DNAME=VALUE`. By default, local builds and Linux CI allow four
threads per CUDA assembler (ptxas). Build jobs and GPU architectures can run several assemblers
at once. If memory is tight, reduce the number of build jobs or set `-DNINFER_PTXAS_SPLIT_COMPILE=1`.

| option | effect |
|---|---|
| `NINFER_SFU_SIGMOID_SILU=ON` | sigmoid and SiLU evaluate `ex2.approx` and a correctly rounded reciprocal on the SFU instead of `expf` and a divide |
| `NINFER_SFU_SOFTPLUS=ON` | the GDN decay gate's softplus runs on the SFU as well, switching to a log1p series where e^x is below 1/16 |
| `NINFER_BF16_RESIDUAL_ADD=ON` | BF16 linear projections are added onto the residual in bf16 instead of fp32 |
| `NINFER_NVCC_SPLIT_COMPILE=N` | Set this option to let nvcc split optimization across N threads. This disables the automatic ptxas setting. Leave `NINFER_PTXAS_SPLIT_COMPILE` empty. `0` uses all cores. |
| `NINFER_PTXAS_SPLIT_COMPILE=N` | Set the thread limit per assembler (`-Xptxas=--split-compile=N`). An empty value selects four threads unless nvcc splits optimization. `1` disables the option. `0` uses all cores. Set only one of the two split options. |
| `NINFER_CUDA_PTX=OFF` | leaves PTX out of the objects, as the release packages do: the build runs only on cards that its listed architectures cover, and the driver compiles nothing for others |
| `NINFER_PTXAS_VERBOSE=ON` | ptxas reports each kernel's registers and local-memory spills |
| `NINFER_CUDA_LINEINFO=ON` | nvcc records each kernel's source lines (`-lineinfo`), so `compute-sanitizer` reports name the file and line and Nsight Compute shows the source beside the SASS; the machine code stays the same, and the kernel images grow about 3.5 times, so the packages grow and their modules load more slowly |
| `NINFER_WEBUI_DIR=PATH` | compiles the WebUI in that directory (an `index.html` or `index.html.gz` at its root) into the server |
| `NINFER_SM120_NATIVE=ON` | on a `120a` build, compiles upstream's native routes instead of the `mma.sync` path (every `120a` build compiles the FP8 A8 and NVFP4 W4A4 units) |
| `NINFER_PDL=ON` | on a `120a` build of the `mma.sync` path, launches the Qwen3.5-core decode-graph kernels as programmatic dependents, so a kernel stages its weights while the one before it finishes (the native routes always do; Gemma 4, Flint, Inkling 2, Muse Glimmer and the Flash-Next family do on every sm_90+ card without the option) |
| `NINFER_TMA_STAGING=ON` | passes the NVFP4 TMA descriptors through device memory with a capturable staging kernel, as Windows builds must, so that path can be tested on Linux (`120a`) |
| `NINFER_MULTICALL=ON` | Linux: links `ninfer`, `ninfer-serve`, `ninfer-calibrate`, `ninfer-perplexity` and `ninfer-ngram-profile` into one executable, `apps/ninfer-multicall`, with the five names as symlinks to it, so the kernel image (about 0.5 GB per architecture) is there once instead of five times; an image built from the source `Dockerfile` uses it |
| `NINFER_MEDIA_SOURCES_DIR=PATH` | reads the release archives `cmake/MediaSources.cmake` pins (FFmpeg and dav1d on Linux, Mbed TLS everywhere) from that directory instead of `third_party/media-sources` (`scripts/fetch-media-sources.sh PATH` fills it) |
| `NINFER_MEDIA_NATIVE_PNG=ON` | decodes PNG images natively instead of through FFmpeg, as Windows builds do by default, so that decoder can be tested on Linux |
| `NINFER_DIRECTSTORAGE=ON` | Windows: fetches the DirectStorage 1.3 runtime and offers `--disk-kv-directstorage` for disk-tier restores |

Build with `89` for the Ada FP8 A8 kernels. Both CUDA variants of the Linux and Windows
releases include them. An `86`-only build can run on Ada with A16 activations.
Use [`--ada-fp8`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--ada-fp8)
to enable FP8 activations on Ada at run time.

The Windows option compiles against Windows headers but has not been run on this line.
At run time, `NINFER_CUDA_SYNC=spin|blocking|yield|auto` selects the CUDA synchronization schedule
(unset keeps CUDA's default) and `NINFER_T2_A8_TILE=off` returns the ternary prefill route to its
64-row kernel.

## Bash scripts

`scripts/` holds the download script, the launcher and the packager, each with a Windows twin.
The download script saves models under `scripts/models` by default and checks their size and
SHA-256. Select a key from the [catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html). The script also downloads each required table or base model.
Set `NINFER_MODEL_DIR` to use the same `models/` directory as direct launches with `--config`.

```bash
export NINFER_MODEL_DIR="$PWD/models"
./scripts/download-model.sh --list
./scripts/download-model.sh qwen38-27b
./scripts/download-model.sh qwen4-35b-a3b-ud-iq4_xs
```

Set `NINFER_MODEL_DIR` to use another model directory. `run.sh` serves `qwen38-27b` and
`qwen36-35b-a3b` with their measured profiles, and any other model or adapter key with its
[launch recipe](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) from `configs/`; options after `--` go to the server.
`NINFER_MODEL` points it at a model path anywhere:

```bash
./scripts/run.sh qwen38-27b
./scripts/run.sh qwen36-35b-a3b
./scripts/run.sh qwen4-35b-a3b-ud-iq4_xs -- --max-context 131072
NINFER_MODEL=/path/to/qwen3_8_27b.ninfer ./scripts/run.sh qwen38-27b int8
```

The launcher uses `build-linux/apps/ninfer-serve` when the executable is not beside the script.
Set `NINFER_SERVER` to select another executable. Profiles and the measurements behind them are in
[launcher profiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html).

Install `zstd` to package a Linux build.
`scripts/package-release.sh` creates Linux `.tar.zst` archives. `scripts/package-release.ps1`
creates Windows 7-Zip archives. Only split archives have numbered suffixes. Names contain the platform, CUDA minor version, architecture list
and source commit; `BUILD-INFO.json` records the version. `build.sh --package` and `build.ps1 -Package`
run the packagers after a build. The Native release workflow builds Debian 13 and Windows packages
with CUDA 12.9.2 and 13.4.3. See [cutting a release](https://iamwavecut.github.io/ninfer-all/docs/maintainer/release-process.html).

## Validation

Make sure that the applications start:

```bash
./build-sm86/apps/ninfer --help
./build-sm86/apps/ninfer-serve --help
```

Run one short generation with the real Qwen3.8 artifact:

```bash
./build-sm86/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Explain prefill and decode in two sentences." \
  --max-context 8192 --max-new 32 \
  --kv-dtype int8 \
  --spec mtp --draft-tokens 3 --lm-head-draft
```

A successful compile does not qualify Linux performance.
Record the GPU, driver, CUDA Toolkit, compiler, workload, and result before you publish Linux measurements.
