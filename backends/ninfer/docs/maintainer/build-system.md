# Build system

NInfer builds from its source tree with CMake 3.28+ and C++/CUDA 20.
`CMAKE_CUDA_ARCHITECTURES` lists one or more of `60`, `61`, `70`, `75`, `80`, `86` (the default), `89` and
`120a` ([several architectures](#builds-of-several-architectures)); configure refuses anything
else. CUDA 12.8 or newer builds `75` and the `sm_8x` targets, a build with `60`, `61` or `70` needs CUDA 12.x
([Pascal](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#pascal-sm_60-sm_61), [Tesla V100](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#tesla-v100-sm_70)), and a build with `120a` needs CUDA 13.1 or
newer except 13.2.0 and 13.2.1, so Pascal/Volta and `120a` cannot share a build.

## Code tiers

Each architecture of a build belongs to a code tier (`ops/common/device_tier.h`): Pascal (`60`, `61`), Volta (`70`),
Turing (`75`), Ampere (`80`, `86`, `89`) and Blackwell (`120a`). CMake defines `NINFER_TIER_*` for
each tier the build carries. Device code selects its instructions by `__CUDA_ARCH__`
(`NINFER_PASCAL_DEVICE`, `NINFER_SM70_DEVICE`, `NINFER_SM75_DEVICE`, `NINFER_PRE_SM80_DEVICE`,
`NINFER_PRE_BLACKWELL_DEVICE`). Host code that sizes a launch, picks a kernel variant or picks a
route asks for the tier of the device it launches on (`device_tier`, `current_device_tier`): a probe
kernel's `cudaFuncGetAttributes` reports which image CUDA loaded on the device, once per device.
A build of one tier answers without asking.

Kernel shapes come in two sets. The Turing set is sized for 64 KiB of shared memory per block; every
other tier runs the standard set, sized for 99 KiB. A kernel whose shape depends on the set takes it
as a template argument (`TuringShapes`) and its launcher instantiates the sets the build carries
(`with_shape_set`). A kernel of one shape for every card asserts against `kMaxSharedBytesPerBlock`
(`ops/common/device_limits.h`), the smaller limit of the sets the build carries.

### Turing tier (`75`)

The Turing tier runs on Turing (`sm_75`: the TITAN RTX and the RTX 20 series; it is measured on a
TITAN RTX). It compiles the `mma.sync` compatibility path. Turing lacks some instructions that the
path uses, and the device helpers replace them:

- `ops/common/pre_sm80.cuh` holds the forms that Volta and Turing share, under
  `NINFER_PRE_SM80_DEVICE` (device code below `sm_80`): `cp.async` as a plain copy with the same
  cache policy and zero fill (`cp_commit` and `cp_wait` are empty), `redux.sync` as a shuffle
  butterfly, the packed conversions in software, and the FP32 products of BF16, FP16 and TF32
  `m16n8` fragments in a fixed summation order.
- `ops/common/sm75_mma.cuh` holds the Turing tensor-core forms. FP16 `m16n8k16` runs as two
  `m16n8k8`, and INT8 `m16n8k32` as four `m8n8k16`. BF16 and TF32 products run on FP16 `m16n8k8`
  with FP32 accumulation for each output whose row of A and column of B hold only FP16 values, and
  as the FP32 product of the same operands for the other outputs. No value is narrowed, and an
  output's route depends on its own row and column only, so every tiling of a product gives the
  same bits. `ninfer_mma_fragments_test` qualifies each helper against an FP64 oracle through the
  PTX fragment layouts. They are defined in every image but Volta's (`NINFER_SM75_FORMS`), so a
  Turing kernel variant compiles in every image that may hold it.
- The Volta image keeps the Volta forms in `ops/common/sm70_emulation.cuh` (no `ldmatrix`, no
  `m16n8` shapes); the Turing image keeps the native `ldmatrix` and FP16/INT8 shapes.

`ops/common/device_limits.h` holds the 1,024 threads that a Turing SM holds:
`resident_ctas_bound()` lowers a `__launch_bounds__` minimum of resident CTAs that a Turing SM
cannot hold to the number it can (ptxas ignores such a minimum, which leaves the registers
unbounded). The Turing shape set differs from the standard one where a kernel does not fit 64 KiB:

- The standard INT8-family prompt kernel needs 93,184 bytes, so a Turing card does not run it
  (`causal_prompt_i8_standard`): every INT8-family prompt runs on the fast kernel with one K/V
  stage, and the `attn_pack_gqa` and `attn_prompt_fast` switches do not exist there.
- Small-T INT8 attention has no 64-key arena tier (`small_t_i8_key_block64`).
- The FP8 prompt kernel takes 16-key tiles (`CausalPromptFp8Shape`), whose separate widened K and V
  stages fit 64 KiB, so V widens during QK. The small-T FP8, NVFP4 and K8V4 shapes of two and three
  16-row tiles widen K and V into one shared tile (`kCausalSmallTCompactKV`); V overwrites K after
  QK.
- The BF16 prompt and small-T attention take their Turing kernels (`bf16/prompt_sm75.cuh`,
  `bf16/small_t_sm75.cuh`; the prompt kernel stages K and V through one buffer), context-KV
  materialization uses 64-key blocks, the rowsplit A8 GEMM runs one stage and the BF16 GEMM rings
  at most two, and the BF16 `n256_k5120` GEMV splits K eight ways at narrow widths.
- The GGUF flash attention of Gemma 4 (`ops/linear/gguf/ggml_fattn.cu`) takes, per tier, the most
  query rows per tile that the tier's device code has, computes without a race and its shared
  memory fits. llama.cpp's Turing kernel has no tile wider than 32 columns, so width 256 takes 16
  rows instead of 32 and width 512 takes 4 rows (32 columns) instead of 8. The 512-wide tiles keep
  Q in shared memory; they race without the combine-loop barrier that the vendored kernel carries
  ([README.ninfer.md](../../third_party/ggml-quants/README.ninfer.md)).
- The cooperative GDN gating projection reads the occupancy of its compiled kernels on the device
  (`bf16_gdn_gating_proj_mma_resident_ctas_per_sm`). A Turing SM holds fewer of these CTAs than an
  `sm_86` SM, so the widest cooperative routes go to the next route that is resident.

Some Ops round private operands differently on Turing. The Op contracts and the oracle criteria
are the same on every tier:

- BF16-cache attention multiplies Q, K and V as their FP16 roundings: a value from 2^-17 to below
  2^16 is unchanged, and a smaller value changes by at most 2^-25. A tile that holds a value of
  2^16 or more is swept again on the per-output FP32 route (`bf16/prompt_sm75.cuh`,
  `bf16/small_t_sm75.cuh`, `ops/softmax_attention/common/bf16_attention.cuh`). The fast sweep and
  the FP32 sweep are separate functions, because in one loop body the FP32 route made the fast
  route spill.
- Every attention PV product with BF16 values rounds the softmax probabilities to FP16 in the
  Turing image, as the INT8-family kernels do on every architecture: BF16-cache causal attention,
  the packed attention of the vision towers, and the context and sliding-window attention of the
  drafters (`pack_attention_p`).
- The wide hyper-connection reads and the routers' prompt calls multiply BF16 matrices and
  activations as their FP16 values, as on Volta (`sm70::bf16_product`): a value below 2^-14 changes
  by at most 2^-25, and what saturation takes from an activation of 2^16 or more is added in FP32.
- An FP16-accumulated product (`mma_f16_f16acc`) rounds its partial sum to FP16 once more per
  16-value step, because it runs as two 8-value steps.

A Turing card selects the legacy Linear route table only (`unified_linear_routes`). Most unified
schedules need more than 64 KiB; a build for Turing alone refuses `NINFER_LINEAR_ROUTES=unified`.

Dense products take the FP16 projections of `ops/linear/sm70`, which Volta runs at every width, where
they are faster than the Op's own Turing kernels. The first column count depends on the format and
the Op, because a fused kernel reads its codes faster than a plain product (`sm70::band`):

| Format | Linear | LinearAdd | LinearSwiGLU | Attention inputs | GDN inputs |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 1 | 6 | 9 | 3 | 4 to 32, then 65 |
| Q4 G64 | 9 | 9 | 65 | 9 | 9 |
| Q5 G64 | 9 | 9 | 9 | 9 | 9 |
| Q6 G64 | 2 | 2 | 2 | 2 | 2 |
| FP8 | 5 | 10 | 9 | 4 | 5 |
| Q8 G32 | 17 | 33 | 48 | 64 | 33 |
| BF16 | 17 | 8 | 17 | 23 | 17 |

T2 keeps its own kernels. Up to 64 columns the products run on FP16 `mma` instructions; wider calls
convert the weights to FP16 slabs for cuBLAS. Calls past eight columns hold workspace, and an
activation of 2^16 or more adds what FP16 saturation took in FP32. The widths come from a Quadro RTX 6000 at 260 W, the median
of seven calls a width at the dense 27B model's shapes, the MoE's Q8 ones and narrower matrices for
Linear. The fused Q4 `gate_up` (34,816x5,120) takes 234 µs at four columns on its own kernel and 753
here, and 8,928 against 2,200 at 128; NVFP4 `down` (5,120x17,408) takes 142 against 159 at four
columns and 3,797 against 1,140 at 128. Some widths inside the bands lose: NVFP4 Linear of 5,120x17,408
at two columns (148 µs against 117), NVFP4 LinearAdd at 17 (375 against 344), and Q4 Linear at 17 to
24 (up to 38% on 4,096x5,120).

These projections also take the prompt calls that `--prefill-a8` gives the integer kernels on newer
cards. Three runs of Qwen3.8-27B in Q4 and Q5 read 4,115 tokens at 883, 866 and 864 tok/s with them
and at 873, 855 and 841 with the integer kernels, with the same reply, and the activations stay in
FP16. `--prefill-cublas` keeps its INT8 route on Turing: 1,210 tok/s on the same prompt.

The Q8 G32 K-split contraction (`ops/linear/q8/q8_ksplit_mma.cuh`) forms its codes as FP16 pairs and
runs FP16 MMA on tiles whose live activations are FP16 values, with the operands and order of the
BF16 route, so the outputs are the same bits. It loads the next K group into registers during the
current group's MMAs. A device profile can run any 8-column K-split tile on four K warps at four
CTAs an SM (`q8_ksplit/<rows>x<k>` -> `kw4`, `ops/linear/q8/q8_ksplit_config.h`); the TITAN RTX
profile does so where `ninfer-calibrate` measured it faster
([TITAN RTX measurements](https://iamwavecut.github.io/ninfer-all/docs/performance/titan-rtx-2026-10.html)).

### Pascal tier (`60`, `61`)

A Pascal card has no tensor cores and a fixed 48 KiB per-block shared-memory limit (no >48 KiB
dynamic shared-memory opt-in). It shares the pre-Turing route helpers (`ops/linear/sm70`, chosen by
`sm70::enabled()` -> `current_device_pre_turing()`), the emulated warp primitives
(`ops/common/sm70_emulation.cuh`, with `sm_60` software `dp4a` and `sm_61` native `dp4a`), and the
cuBLAS wide projection path from `cublas_min_tokens()` (65) onward, while replacing Volta's WMMA
and >48 KiB kernels with dedicated <=48 KiB FP32 SIMT units compiled into Pascal-only object
libraries (`ninfer_ops_sm60`, `ninfer_causal_cache_sm60`, `ninfer_small_t_i8_sm60`):

- Narrow native dense projections (`ops/linear/sm60/sm60_small.cu`) for all 9 weight formats,
  `project` and fused `swiglu`, in both `RowSplit` and `RowSplitPanel` layouts with zero workspace.
- Causal-cache prompt and split-KV small-T attention (`ops/softmax_attention/dense/causal_cache/sm60/`)
  across all 9 supported KV formats (`bf16`, `int8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`,
  `fp8`, `nvfp4`, `k8v4`; rejects `bf16p`), including `Partial=true` for `--tensor-attention positions`.
  The sealed formats' kernels
  ([Sealed KV cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/sealed-kv.html)) are one
  source for every target.
- GGUF FlashAttention (`ops/linear/gguf/ggml_fattn_pascal.cuh`) across all KV formats and head widths
  (`64..512`), while `sm_61` GGUF dense/MoE products stay on NInfer's `dp4a` MMQ/MMVQ routes.
- Out-of-place `<=16 MiB` chunked scratch fallback in `src/artifact/permute_row_split.cu` when a
  panel row exceeds 48 KiB SMEM (such as `Q8_G32_FP16` at `K=17408`).

### Volta tier (`70`)

A Volta card runs its own projection routes (`ops/linear/sm70`, chosen by `sm70::enabled()`), its
decode attention (`small_t_sm70_*.cuh`, in units compiled for `70-real` alone), its single-row
prompt attention (`sm70/prompt.cu`) and its
GGUF MoE matrix product (`ggml_bridge_sm70.cuh`, chosen in `moe_matrix_product` by the device's
tier); those kernels' `mma.m8n8k4` bodies exist in the Volta image only, except the small-T
projection's, which the Turing image has too. Its projection weights take the
panel layout on the ranks whose device runs Volta's code (`apply_device_layouts`). Its route
catalog holds the GDN prefill switches alone.

### Ada FP8 (`89`)

Both release matrices include `89`. CMake uses the requested architectures to enable
the plain E4M3 `m16n8k32` instruction on Ada. The FP8 A8 projection kernels compile for
`89` and, when present, `120a`. The native expert kernels also serve older GPUs with
A16 activations, so they keep the full set of images, including a separate `89` image
when the build shares common code with `86`.

On Ada, the loader keeps stored A8 permissions only with `--ada-fp8`. The flag requires
a build that lists `89`. Qwen3.5 rejects a rank that runs neither Ada nor Blackwell.
Qwen4Exp uses A16 on that rank. Blackwell keeps its native routes with either setting.
The unified shapes' A8 TMA schedules
stay `120a`-only (`cp.async.bulk.tensor`, block-scaled MMA); a card without the `120a` image
routes FP8 A8 through the legacy table's plain schedules at every width for the registered
shapes (`ops/linear/common/route_table.h`). NVFP4 has no `sm_89` path and stays `120a`-only. The
runtime-shape A8 route (a tensor-parallel rank's share of a projection, `fp8_general_a8`) is the
unified TMA route alone, so Ada uses A16 for those shapes.

### Blackwell tier (`120a`)

A card that runs the `120a` code also takes the FP8 A8 and NVFP4 W4A4 routes and the fast NVFP4
prompt kernel (`NINFER_SM120_FP8`, `NINFER_SM120_NVFP4`: the build carries them). Only Blackwell ranks keep A4 permissions. They also keep stored A8 permissions
regardless of `--ada-fp8`. The FP8 A8 MMA here is the block-scaled `kind::f8f6f4` form, against
the plain E4M3 `m16n8k32` form the `sm_89` image runs ([Ada FP8](#ada-fp8-89)). The
warp-specialized TMA kernels are compiled for `120a` alone (`ninfer_nvfp4_non_rdc`); the other
Blackwell-only instructions compile as traps in the other images of the build
(`NINFER_PRE_BLACKWELL_DEVICE`), which no launch reaches.

### Builds of several architectures

A build may list several architectures, for a layer pipeline across cards of different tiers in
one process (`--devices`): for example `60;61;70;75;80;86;89` with CUDA 12.8 or `75;80;86;89;120a` with
CUDA 13.1. CUDA loads on each card the image of the newest listed architecture that the card runs,
and the host follows that image's tier for every launch, so each card runs the kernels, routes,
route catalog and built-in profile of its own single-architecture build. The route catalog and its
digest are per tier (`calibration_route_catalog`), so a calibrated profile entry applies to the
same card in any build that runs it on the same tier. `DeviceContext` admits ranks of different
compute capabilities when each runs the build's code ([pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html)).
Compile time and binary size grow with the number of architectures.

Most objects carry machine code for each listed architecture. A card of `sm_89`
runs `sm_86` code, and the compiler emits the same instructions for both except where a kernel
converts FP8 values: one instruction on `sm_89`, a software routine on `sm_86` that makes an FP8
kernel up to eight times as long. A build that lists both 86 and 89 therefore compiles `sm_89` code
for FP8 tensor-core instructions and units that convert FP8 values, including FP8 weights, NVFP4
scales and the KV formats with FP8 or NVFP4 planes (`ninfer_cuda_fp8_units` in `cmake/NinferTargets.cmake`, called by the targets'
CMake files). `src/ops/common/fp8_device.cuh`, through which device code takes the vendor's FP8
conversions, stops the compilation of any other unit of such a build. In release 2026-12-06.7,
96 % of the kernels had identical `sm_86` and `sm_89` code, and an RTX 4090 that ran the `sm_86`
images of every unit, the FP8 ones included, decoded Ternary Bonsai 2 27B within 0.4 % and
Qwen4-35B-A3B within 0.5 % of its `sm_89` images. `sm_80` code does not replace `sm_86` code the
same way: on an RTX 3090 it decoded 0.6-0.9 % slower and started answers 1.5-4.6 % later.

With `NINFER_CUDA_PTX=ON`, the default, the objects also carry PTX for one architecture, the newest
generated one below `120a`. The driver compiles it at load time for a card outside the list, such
as a Hopper or data-center Blackwell card. `compute_120a` PTX would run only where the `sm_120a`
code already runs, and older PTX only on cards that the newer PTX serves too. The release packages
are built with `NINFER_CUDA_PTX=OFF`: their launchers admit only the cards that `architectures.txt`
lists, and PTX was a quarter of their device code.

`CMAKE_CUDA_ARCHITECTURES` holds the generated set, `<arch>-real` entries beside the one PTX
architecture; `NINFER_ARCHITECTURES` keeps the listed names for `--version`, the refusal of an
unsupported device and the portable launchers' `architectures.txt`.

In a build of several architectures, a route family whose kernels only one tier launches compiles
for that tier alone, without PTX (`ninfer_ops_route_family` in `src/ops/CMakeLists.txt`): the FP8
A8 and NVFP4 W4A4/A4 units and the fast NVFP4 prompt kernel for `120a`, and the FP16 projections
(`src/ops/linear/sm70/`) for the listed ones of `60`, `61`, `70` and `75` (the small-T kernels for
`70` and `75`), or for the first listed architecture in a build without them, where they link and
never run. Their entry points refuse, or their route predicates decline, every
other card before a kernel launch, and the tier definitions stay those of the whole build, so every
gate decides as in a single-architecture build. CUDA 13 gives every translation unit its own host
stub of a template kernel (`-static-global-template-stub`). CUDA 12 merges the stubs of identical
instantiations, and the runtime may then look a kernel up in the module that has fewer
architectures, so under CUDA 12 (the Volta family) a kernel template that such a unit instantiates
must not be launched on another tier's card from any other unit.

In multi-tier builds with PTX off and CUDA 12.9 or later, the unified-only Q4, Q5, Q8 and
BF16 Linear and fused projection units omit images for Pascal and Turing. Both routers select
legacy schedules on those cards, even when a caller forces the unified table. The other tiers
keep their images. CUDA 12.9 sets `--static-global-template-stub=true` on these units to keep
their template launches local. NVFP4 retains its images because its INT8 policy can reach
unified launches from legacy schedules.

Windows releases enable `NINFER_WINDOWS_KERNEL_DLL` (local default OFF). The GGML kernels
and the INT8-family small-T attention units use a shared library, `ninfer_kernels`, with the same
architecture set, while the other components remain static. The Windows loader refuses a PE image
whose `SizeOfImage` exceeds `0x77000000` (1904 MiB), below the linker's 2 GiB; the split keeps
both the runtime DLL and the kernel DLL within that limit. The DLL composition lives at the end of `src/ops/CMakeLists.txt`.
The GGML bridge exposes functions and plain values; it imports no mutable globals or virtual
tables. CMake exports those functions and stages the DLL beside consumers. Their compilation uses
an object library with the static build's target name and flags; the DLL target links those
objects. DLL export definitions therefore do not affect the CUDA compilation target.
The attention units form the static archive `ninfer_small_t_i8`, linked whole into the DLL
(`ninfer_export_archive_instantiations` in
`cmake/NinferTargets.cmake`). `dumpbin` lists the archive's public symbols, and a
module-definition file names only the explicit instantiations of `launch_small_t_i8_tiled`,
`launch_small_t_i8_pipelined` and `launch_small_t_i8_sm70`, one per unit; CMake merges it into the
automatic exports. The archive's own link step writes that file:
generated by a custom command of the DLL, it would make Ninja build the whole archive before any
object of a target that links the DLL, and every object shard would compile all its units.
Exporting all their symbols would name every
kernel the units instantiate, and a DLL can name at most 65535 exports. The units' sources are the
same in every build, so other builds keep their cache entries. The units hold kernels and their
launches only: the tier routing (`int8/small_t_dispatch.cpp`) is host code in the Ops. The DLL links
its own copy of the device layer's launch helpers (`core/device_launch.cpp`), which call the DLL's
own CUDA runtime, the one that registered its kernels.
The DLL also owns the device-tier probe with its cache and the installed device route profiles,
each compiled as a separate object library. Both the GGML bridge and static Ops call their exported
functions, so there is one tier cache, one profile store and no circular library dependency. With
the DLL option off, both remain in the Ops archive.
The compile PDB is fixed to `CMakeFiles/ninfer_ggml_quants.dir/ninfer_ggml_quants.pdb` in both modes:
CMake otherwise changes `/Fd`
from the static library's named PDB to a directory for object libraries, changing the cache key.

Product commands and prerequisites are in the README's [Quick start](https://iamwavecut.github.io/ninfer-all/#quick-start) and
[Building](https://iamwavecut.github.io/ninfer-all/#building) sections; test and measurement workflows live in
[tests](https://iamwavecut.github.io/ninfer-all/tests/) and [benchmarks](https://iamwavecut.github.io/ninfer-all/bench/).

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA.
The default configuration is Release. Ninja links and archives share the single-slot
`ninfer_link` pool; compilation uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `NINFER_BUILD_APPS` | ON | CLI, HTTP server, perplexity evaluator and `ninfer-calibrate` |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `NINFER_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |
| `NINFER_STATIC_CUDA_LIBS` | OFF | Statically link CUDA runtime and cuBLAS; with `NINFER_CUDA_PTX=OFF` on Linux, cuBLAS without the code that the listed architectures do not run (`cmake/cublas_cards.py`, `nvprune`) |

The opt-in kernel, build and platform options (`NINFER_SM120_NATIVE`, `NINFER_PDL`,
`NINFER_MULTICALL`, the SFU and Windows options, and the rest) are listed in the
[Linux build guide](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#build-options).

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg belongs
to model media decoding and remains required when apps are disabled. Mbed TLS and spdlog are
needed only for product support. A Python 3 interpreter is found when tests are configured or the
build reduces cuBLAS. The larger Python pytest suites and conversion/evaluation scripts run
separately from CMake and CTest.

Python 3.11 describes the maintained environment, not a configuration version gate. The CUDA
version gates refuse the releases that miscompile a target's kernels: a `120a` build refuses CUDA
12.8 and 12.9 and CUDA 13.2.0 and 13.2.1, a build with `70` refuses CUDA 13
([CUDA toolkits](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#cuda-toolkits) has the measurements). The generated
`ninfer_build_id.h` records the compiler release and the architectures as `NINFER_TOOLCHAIN`, which
`--version` and the startup log print.
Windows builds find vcpkg's FFmpeg without imposing library version floors; Linux builds compile
the release that `cmake/MediaSources.cmake` pins. Actual language/API support is exercised by
compilation and tests.

The checked-in `CMakePresets.json` provides:

- `release`: Release product binaries, tests and benchmarks disabled;
- `dev`: Release products, tests and benchmarks enabled;
- matching build presets and a `dev` test preset with failure output enabled.

Both configure presets use `build/`. Switching between them explicitly resets all three build
options; it does not create independent build trees. Build with `cmake --build build -j`.
For a separate configuration, override the binary directory with `-B build-<name>` and use that
directory in subsequent build/test commands.

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA and Threads, takes FFmpeg from vcpkg on Windows,
and exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. With the
product targets, `cmake/NinferMbedTLS.cmake` compiles Mbed TLS from its pinned release archive in
`NINFER_MEDIA_SOURCES_DIR` as cpp-httplib's TLS backend on every platform. The whole
`ninfer::httplib` target defines `CPPHTTPLIB_MBEDTLS_SUPPORT`, so every user of the header sees
one class layout. Windows builds fetch that one archive
(`-DNINFER_MEDIA_SOURCES_ONLY=MBEDTLS -P cmake/FetchMediaSources.cmake`).
On Linux, `cmake/NinferFFmpeg.cmake` builds dav1d and FFmpeg as static PIC libraries from the release
archives in `NINFER_MEDIA_SOURCES_DIR` (an `ExternalProject` each, through the compiler launcher)
and records their versions, digests and options in `third_party/media/sources.json` of the build
tree, which the packager reads. `scripts/fetch-media-sources.sh` downloads those archives; the
configure step only checks that they are there. External include
requirements follow their consuming targets. `cmake/NinferTargets.cmake` provides private
project includes and the two CUDA archive policies.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `ninfer_core` and its device layer `ninfer_core_device` (device binding, launches, device waits, peer preflight, tensor-parallel exchange), which the standalone tools in `tools/` link alone |
| `artifact/` | `ninfer_artifact` |
| `text/` | `ninfer_text`, including bundled utf8proc C source |
| `media/` | `ninfer_media_decode` |
| `ops/` | `ninfer_ops`, `ninfer_nvfp4_non_rdc` |
| `models/` | `ninfer_model_loading`, `ninfer_model_runtime` |
| `runtime/` | `ninfer_runtime_support`, `ninfer_engine` and its `ninfer::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `ninfer_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html) and [Op development](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration. Any
  other target links the owner's library and never compiles the unit again: the copy would miss
  the compile settings and link requirements the owner declares. Configure fails when a unit
  under `src/` compiles in two targets (`ninfer_check_source_owners`, `cmake/NinferTargets.cmake`).
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8. Each manifest lists
  all its shape filenames and their actual `.cpp`/`.cu` extensions.
- Models separate loading, frontend, execution and Program source lists while retaining the
  distinct immutable-loading and mutable-runtime targets. Checkpoints/recipes do not define
  additional compile owners.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

`ninfer_core_device`, `ninfer_core` and `ninfer_ops` compile whole-program: no relocatable device code (RDC) and no
device link. Every device symbol is defined and used in one translation unit. A change that needs a
device symbol across translation units has to bring RDC back to its target and measure the cost:
under RDC ptxas lowers a shuffle from a computed lane to an out-of-line call and stops pipelining
loads across loop back edges.

Without RDC each translation unit is its own CUDA module, which CUDA loads lazily, at the first
launch of one of its kernels. The INT8-family small-T attention keeps one unit per tier, width,
geometry and input (below), so a request paid a module's parse whenever it first reached a width.
A Program loads those modules at startup
(`ops::causal_softmax_attention_load_modules`, from the Program constructor): every appending width
up to its widest call and, with MTP, the drafter's cached width 1. `cudaGetKernel` on one anchor
kernel of each unit parses the module without loading kernel code into the context, so free device
memory after startup does not change.

The causal-cache attention keeps its routing and its kernels in separate translation units, so an
edit compiles only what it changes. Host launchers (`small_t.cpp`, `fp8/small_t.cpp`,
`nvfp4/small_t.cpp`, `k8v4/small_t.cpp`, `int8/small_t_dispatch.cpp`, `prompt.cpp`) pick the kernel,
shape and coding of each launch and pass plain launch arguments (`SmallTPartialLaunch`,
`SmallTI8Launch`, `PromptLaunch`) to kernel units that CMake generates from
`dense/causal_cache/kernel_unit.cu.in` (`src/ops/softmax_attention/sources.cmake`): one explicit
instantiation of a launcher template each, three in a prompt unit. The small-T BF16, bf16p, FP8,
NVFP4 and K8V4 kernels have one unit per geometry and input, the prompt kernels two per geometry and
block-table form, and the INT8-family small-T kernel one per tier, query width, geometry and input.
A prompt unit instantiates the fast INT8-family launch, the standard INT8-family launch over the
codings with packed int4 values and the BF16 launch in this order: NVVM compiles a kernel
differently after other kernels of its module, and the standard kernels of the packed codings
compiled alone run rk4v4 and rk4v4-e8 prompts 2-6 % slower on an RTX 4090. The standard kernel over
INT8 values runs int8-g64 prompts 1-2 % faster on an RTX 3090 and an RTX 4090 compiled alone, in
the second prompt unit.
Volta's kernels have units of their own, compiled for `70-real` alone in a build of several
architectures. The split reducers (`small_t_reduce.cu`, `nvfp4/small_t_reduce.cu`,
`k8v4/small_t_reduce.cu`) and the fast prompt merge (`int8/prompt_fast_merge.cu`) are units of their
own. A kernel header is included only by the units that launch it; a host header that both sides
read carries no device code.

`ninfer_nvfp4_non_rdc` explicitly disables separable compilation and device-symbol resolution. It
contains the warp-specialized Linear, LinearSwiGLU and causal-attention NVFP4 sources that depend
on `setmaxnreg` register transfer, which RDC would discard. Their owning family manifests register
these sources into that target; host launchers connect them to the normal Ops. No CUDA target
records source lines unless `NINFER_CUDA_LINEINFO=ON` ([build options](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#build-options)).
The tables change no machine code: the CUDA 13.4 Linux package of November 22, 2026 had the same
109,406 kernel code sections with and without them. With them its runtime library took 2,566 MiB
instead of 939 MiB, the sm_86 images 5,858 MiB expanded instead of 1,615 MiB, and on an RTX 3090
Inkling 2's CUDA graphs became ready after 1.0 and 0.78 s instead of 0.41 and 0.30 s (two runs
each; peak host memory 1,016 to 1,023 MiB in both builds).

Whole-program compilation is not a speed lever on every card. On the RTX 3090 (sm_86, CUDA 12.8, 27B
DFlash2 bundle, rk4v4 KV, three interleaved rounds) the base line measured the switch at
pp512/pp2048/pp8192 +0.4/-0.6/-1.4% and decode within +-0.3%, all inside run-to-run spread, while
the server binary grows from 498 to 637 MB; the sm_89 fork reported +2.7-4.9% prefill from it. What
it buys everywhere is the code generation described above; re-measure speed before attributing a
gain to it on a new architecture or toolchain.

Source-list maintenance must preserve language, architecture, RDC mode, device-link ownership
and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

## Include boundaries

The value types of the in-tree interface live in one header per domain under `include/ninfer/`:

| Header | Types |
|---|---|
| `base.h` | `TokenId`, shared limits and defaults |
| `model_enums.h` | Engine purpose, KV capacity mode, speculative drafting, weight residency |
| `kv_cache_storage.h` | `KvCacheStorage` (`--kv-dtype`) |
| `startup.h` | startup phases, events and observer |
| `engine_options.h` | `EngineOptions` and the options it holds |
| `request.h` | requests, prompts, media, tool calls, streamed output, `GenerationResult` |
| `observability/execution.h` | per-request timings, speculative counters, materialization diagnostics |
| `observability/resources.h` | memory and resource summaries |
| `observability/snapshot.h` | `RuntimeStats`, model metadata and residency, slot state, `LoadSummary` |

`include/ninfer/types_fwd.h` declares every struct, class and enum of these headers. A header that
names a type only by reference or pointer, or an enum without its enumerators, includes
`types_fwd.h` instead of the defining header; the file that reads the members includes the
definition. `include/ninfer/types.h` lists all of them, and only `include/ninfer/engine.h` includes
it, which also keeps the declarations consistent with the definitions. Other code includes the
header that defines the types it uses, so a change to one domain recompiles only the code of that
domain. CUDA translation units under `src/` take only `base.h`, `model_enums.h`,
`kv_cache_storage.h` and `startup.h`. `scripts/check-include-boundaries.py` fails when a file other
than `engine.h` includes `ninfer/types.h`, when a `.cu` under `src/` reaches `engine.h`,
`engine_options.h`, `request.h` or `observability/`, or when `types_fwd.h` and the definitions
disagree; CI runs it.

Kernel units do not reach the host API headers either. `src/core/device.h` (device contexts,
streams, events), `include/ninfer/ops/linear.h`, `include/ninfer/ops/softmax_attention.h`,
`src/core/paged_kv_cache.h` and `src/ops/common/device_route.h` (device route profiles) change
often and most host code includes them; the types a kernel launch needs are in
`src/core/device_launch.h` (`CUDA_CHECK`, the shared memory limit, launch facts),
`include/ninfer/ops/linear_policy.h`, `include/ninfer/ops/softmax_attention_envelope.h` and
`src/core/paged_kv_view.h`, which the heavy headers include, and a launch that consults the device
profile includes `src/ops/common/device_route_lookup.h`. A change to the host API then recompiles
host code, not the kernels: a heavy attention unit costs 66-75 minutes of one compiler on a hosted
Linux runner. The check fails when a `.cu` under `src/ops/` reaches one of the five heavy headers,
unless `HOST_API_UNITS` in the script lists it as a unit that implements or calls that API and
includes the header itself.

Headers that many kernels read keep apart what changes for other code:

| Header | Holds | Kept out, and where it is |
|---|---|---|
| `src/core/weight.h` | `Weight`, `QuantLayout`, an opaque `QType` | the stored formats and ggml block shapes: `src/core/qtype.h` |
| `src/core/arena.h` | `DeviceArena` (`WorkspaceArena`), `DeviceSpan` | `DeviceBuffer` (`device_buffer.h`), pinned host memory (`pinned_memory.h`), the WDDM budget switch (`wddm_budget.h`) |
| `src/ops/linear/gguf/ggml_bridge_args.h` | epilogues, `MoeRouting`, the decode-call arguments, an opaque `GgmlType` | the bridge's entry points and block type values: `ggml_bridge.h` |

A new storage format then recompiles the code that names formats, not every kernel that reads a
`Weight`, and a new GGUF entry point or block type compiles the bridge's dispatch, not its 40
kernel units; the check fails when one of those units (`ggml_vec_*.cu`, `ggml_mmq_*.cu`,
`ggml_fattn.cu`) reaches `ggml_bridge.h`. The bridge's internals keep the vector kernel's launches
(`ggml_bridge_vec_launch.cuh`) apart from the matrix kernel's (`ggml_bridge_mmq_launch.cuh`), so an
edit of one family's launches compiles that family's 20 or 19 units and the dispatch, and the check
fails when a unit of one family reaches the other's.

The causal-cache attention (`src/ops/softmax_attention/dense/causal_cache`) keeps its routing and
its kernels apart (see "CUDA compilation boundaries"). The check fails when a host launcher there
(`*.cpp`) reaches a kernel header (`*.cuh`) other than `geometry.cuh`, or when a kernel unit's
header (`*_launch.cuh`) or a reducer or merge unit (`*_reduce.cu`, `*_merge.cu`) reaches a routing
header: `route.h`, `small_t_launch.h`, `small_t_invocation.h`, `int8/small_t_route.h`,
`prompt_launch.h`, `prompt_policy.h`, `int8/prompt_fast_plan.h`, `core/paged_kv_view.h` or
`ninfer/ops/softmax_attention_envelope.h`. A routing edit then compiles no kernel, and a kernel
edit compiles only that kernel's units. Facts both sides read live in small headers of their own
(`prompt_shape.h`, `small_t_policy.h`, `int8/coding.h`).

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the four product executables, or with `NINFER_MULTICALL`
one multi-call executable that bundles them. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/tests/`, `build/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.
