# Build NInfer-all on Windows

For a ready-to-run build, [install the Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html).
Check the [GPU targets](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) before selecting a toolchain.

Native Windows builds run the same engine as Linux: one model per server with concurrent
requests, the context cache, speculative decoding, Vision, and the OpenAI, Anthropic and llama.cpp
APIs, and pipeline stages over several GPUs (`--devices`), which exchange their boundary rows
through pinned host memory under WDDM ([pipeline stages](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html)). The
README inside a release archive is [`release-archive-windows.md`](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html);
this guide is for a checkout.

**Status.** The last full native build and test run was in October 2026: every target of a `75`
build and of an `86` build with Visual Studio 2022 (MSVC 14.44) and CUDA 12.8, the test suite on a
TITAN RTX (TCC, and WDDM for the virtual-memory tests) and an RTX 3060 (WDDM), run by a contributor.
This repository has no Windows test host. CI compiles the host code of every translation unit with
MSVC 14.44 for `60;61;70;75;80;86;89` (CUDA 12.9) and `75;80;86;89;120a` (CUDA 13.4) on each change
to the build inputs (`scripts/check-host-compile.py`), but that host check builds no device code.
The separate `Native release` workflow compiles
and links the release products for two CUDA versions, checks their device images and tests `--help`
without the Toolkit on `PATH`. It has no GPU and does not qualify inference or performance.
The October 22 [dual-CUDA release run](https://github.com/iamwavecut/ninfer-all/actions/runs/39741764110)
completed native linking, device-image checks, startup checks, archive verification and upload
for both variants.
The Windows-only DirectStorage option below has not been run.

MSVC builds delay-load `nvcuda.dll`, so `--help` can run without an NVIDIA driver.
GPU execution still requires a compatible driver and device.

Users run `120a` builds from `scripts\build-native.bat` with Visual Studio 2026 Build Tools and
CUDA 13.4 on an RTX 5070 Ti, and `89` builds with CUDA 13.4 on RTX 4090s
([field reports](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html)).

## Requirements

- Windows 11 x64 and a recent NVIDIA driver;
- Visual Studio 2022 with MSVC 19.44 (toolset 14.44, Visual Studio 17.14) and CUDA 12.8 or newer
  for `75`, `80`, `86` and `89` (and CUDA 12.8 or 12.9 for `60`, `61` and `70`), or Visual Studio 2026 with CUDA 13.1 or newer for `120a` except 13.2.0 and 13.2.1
  ([CUDA toolkits](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#cuda-toolkits));
- CMake, Ninja and [vcpkg](https://github.com/microsoft/vcpkg), which provides FFmpeg through
  `vcpkg.json`; the build compiles Mbed TLS, the TLS library of
  [HTTPS media URLs](https://iamwavecut.github.io/ninfer-all/docs/media.html#trusted-certificates), from the release archive that
  `scripts\build-native.bat configure` and `scripts\build.ps1` fetch into
  `third_party\media-sources`;
- the Microsoft Visual C++ runtime to run the executables, and a `.ninfer` artifact.

Configure stops on an MSVC older than 19.44: cl 19.38 (Visual Studio 17.8) computes the overflow
flag of `core::wide_add` wrongly at `/O2` when its inputs are constants, so `ninfer_wide_math_test`
fails, and 19.39 to 19.43 were never qualified. Update Visual Studio 2022 to 17.14, or install its
14.44 build tools beside an older default toolset and open the environment with
`vcvars64.bat -vcvars_ver=14.44`, as `scripts\build.ps1` does.

CUDA 12.8 refuses MSVC v145 (`C1189: unsupported Microsoft Visual Studio version!`), the compiler
of Visual Studio 2026, and `nvcc` takes whatever `cl.exe` comes first on `PATH`. With both Visual
Studio versions installed, build `86` and `89` from the VS 2022 environment (its `vcvars64.bat`
imports the compiler together with `INCLUDE` and `LIB`; adding only the compiler's directory to
`PATH` leaves the standard headers missing).

## Build

Both release variants include `89` for the Ada FP8 kernels. For a local RTX 40 series
build, use `-Arch 89`. FP8 activations on Ada require
[`--ada-fp8`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--ada-fp8) at run time.

`scripts\build.ps1` imports the VS 2022 BuildTools environment itself, forces CUDA 12.8 and the
Ninja generator, and builds into `build-ninja`:

```powershell
.\scripts\build.ps1                       # configure and build
.\scripts\build.ps1 -Test                 # then run the test suite
.\scripts\build.ps1 -Target ninfer-serve  # one target
.\scripts\build.ps1 -Arch 89              # another architecture (75, 80, 86 or 89)
```

The same build by hand:

```powershell
cmake -S . -B build-windows -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_TOOLCHAIN_FILE=C:\path\to\vcpkg\scripts\buildsystems\vcpkg.cmake `
  -DVCPKG_TARGET_TRIPLET=x64-windows -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-windows --parallel
```

`scripts\build-native.bat` builds against a prebuilt vcpkg triplet tree instead of the vcpkg
toolchain, with Visual Studio 2026 and CUDA 13 by default, for `120a`. Run
`vcpkg install --triplet x64-windows` in the checkout once: in manifest mode vcpkg installs the
packages of `vcpkg.json` into `vcpkg_installed\x64-windows`, and the script takes that tree when it
holds FFmpeg. The vcpkg that Visual Studio bundles has only this mode. Otherwise the script takes
the classic tree of a standalone vcpkg, `%NINFER_VCPKG_ROOT%\installed\x64-windows` (`C:\vcpkg` by
default). Then run `scripts\build-native.bat configure`, then `build`, or `target ninfer-serve` for
one target. The script passes the tree to CMake as `NINFER_VCPKG_TREE`; `cmake\FindFFMPEG.cmake`
finds FFmpeg there, and the build stages the triplet's DLLs beside every executable.
`NINFER_VCVARS`, `NINFER_GENERATOR`, `NINFER_CUDA_PATH`, `NINFER_VCPKG_TREE`, `NINFER_VCPKG_ROOT`,
`NINFER_VCPKG_TRIPLET`, `NINFER_CUDA_ARCH` and `NINFER_BUILD_DIR` override its defaults. A
configure without the toolchain and without `NINFER_VCPKG_TREE` reads the classic tree that the
`VCPKG_ROOT` and `VCPKG_TARGET_TRIPLET` environment variables name.

A standalone `.cu` probe outside the build tree can be compiled with `nvcc` directly from
PowerShell (Git Bash rewrites MSVC-style flags into paths). Keep probe builds out of the
repository root: `nvcc` writes `.exp` and `.lib` files next to the output.

Windows builds differ from Linux builds in three places: they decode PNG images natively (a
prebuilt FFmpeg tree may have no PNG decoder), they pass the NVFP4 TMA descriptors through device
memory, since MSVC cannot pass them by value, and WDDM charges pinned host memory against the
card's memory, on every card the process uses. The loader fills each GPU's weight arena before it
registers the mapped and pinned blocks. This includes the zero fill for `--memory-plan`.

For host experts the loader keeps 4 GiB free in the shared GPU memory segment with the least room
(DXGI's budget, about half the RAM, less current usage). It plans excess experts in `VirtualLock`ed
host memory while available RAM less 4 GiB holds them (`--expert-locked-mib`). WDDM does not charge
those pages to shared GPU memory. The loader checks the shared budget again before registration.
If the budget fell, only whole parts that still fit are pinned beside the required weights. The
additional overflow stays in the artifact's files and can increase disk reads. The automatic host
tier of the context cache uses the remaining budget. `--expert-host-mib N` replaces the automatic
pin limit for experts.
The block pins up to `N` MiB until the host refuses a part, and a later startup pin may then fail.
Under WSL2 host experts read the same budget through `/dev/dxg`; it does not depend on the memory
WSL2 is given, and without it they pin until the host refuses a part, then give up to 4 GiB of it
back. The host images of the families with a context cache of their own (Gemma 4,
Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and Qwen3.8-Flash-Next's) pin their budget
(`--host-cache-mib`, 8 GiB by default) only while shared GPU memory keeps 1 GiB for later pins.
On Windows and WSL2, Qwen3.8-Flash-Next's family pins pages when it stores or restores images.
The other families pin at startup in parts of 1 GiB. A pin the host refuses gives back at least 1 GiB of
the pages no image holds; the budget shrinks to the pages that stayed pinned, and the startup log
warns how much of it could not be pinned. Windows also charges pinned memory to the commit limit
(the RAM plus the pagefile), so a small or system-managed pagefile can refuse a pin while RAM is
free; the error then names the commit limit, and a larger fixed pagefile raises it. Every Windows
build offers `--wddm-evictable-budget`,
which sizes the KV cache against the card's memory less the weights and a 512 MiB desktop floor
instead of what is free at startup, and commits the device arenas at startup. Another process that
later takes memory makes WDDM page some of this process's memory out, which slows generation until
it comes back. WDDM may queue a device's copies behind one another whatever their streams. The
exchange of Flash-Next native host experts, which put a host-to-device copy behind a device-side
wait for the host, hung under WSL2 with queued copies; it uses mapped host memory and a copy kernel on Windows and under WSL2
([native host banks](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)). GGUF host experts with staged
misses, whose service copies the missing experts while a replayed layer waits for them on the
device, hung while the warm-up prepared the CUDA Graphs on Windows, and so did a copy kernel the
service launched beside that wait on some drivers (591.59 on an RTX 3060). On Windows and under
WSL2 the service only lists a decode or verification call's copies in pinned memory: a kernel that
the call runs after its cached experts waits on the device for the list and copies the experts
from where they are, so the service submits no device work
(`NINFER_MISS_COPY_KERNEL=0` forces the copy engine, `1` the kernel on any driver). The pinned
expert block is registered as mapped, and kernels read it at the device address CUDA gives each
registered part: under WDDM that address may differ from the host's, and an RTX 4090 D faulted
reading the host address. Native Qwen
MoE, Gemma MoE, Flint, DeepSeek-V4.1-Flash and Inkling 2 with host or disk experts deliver the
missing experts while a replayed graph waits for them on the device, and on Windows such graphs
hung (below), so on Windows and under WSL2 these placements decode without CUDA Graphs unless
`--cuda-graph` asks for them: only the host waits for the delivery, which copies with the copy
engine (`NINFER_MISS_COPY_KERNEL=1` forces the kernel), and Gemma MoE, Flint, DeepSeek-V4.1-Flash
and Inkling 2 keep 64 MiB free for kernel loading instead of their 320 MiB graph reserve. With
`--cuda-graph` their delivery runs every copy of a call and of the work after it (layer banks,
promotions, the cache's rounds) as the same kernel, reading the pinned block at its device addresses
(`NINFER_MISS_COPY_KERNEL` forces either copy here too). What graphs gain over eager decode there
has not been measured. A decode or verification
call's launch is a grid of 32 blocks at the device's greatest stream priority; a prompt chunk's
copies (its layer banks) run on an eighth of the device's multiprocessors, at least 4 blocks, so
the chunk's kernels keep the rest. Forced on Linux with Inkling 2 Mini GSQ-RCO IQ2_S, host experts
and a 3.1K-token prompt (the flags of #500), 32 blocks for every copy prefilled 14% below the copy
engine on an RTX 3060 (1.10k against 1.28k tokens/s) and 17% below on an RTX 4090 (4.52k against
5.41k); of 4 to 64 blocks for every copy, 4 cost least on the RTX 3060 (1.19k) and 8 to 16 on the
RTX 4090 (5.03k to 5.06k; 4 blocks 3.55k), and the stream priority changed nothing. With the
prompt's copies on their eighth the RTX 3060 prefilled at 1.19k (4 blocks; copy engine 1.27k,
32 blocks 1.10k) and the RTX 4090 at 5.04k (16 blocks; copy engine 5.40k, 32 blocks 4.56k), 6-7%
below the copy engine, and the RTX 4090 with disk experts at 2.44k (copy engine 2.42k, 32 blocks
2.18k to 2.45k); Gemma 4 26B-A4B prefilled at 3.90k with host experts and 1.74k with disk experts,
as with 32 blocks (copy engine 3.86k and 1.73k). Decode, whose calls keep 32 blocks, stayed within
the runs' spread. Earlier, with 32 blocks on an RTX 4090 (PCIe 4.0 x16, 5,753-token prompt, 128
tokens), Flint and Qwen3.6-35B-A3B with host experts prefilled 0.8-1.7% faster with the kernel than
with the copy engine, the five families with disk experts 0.9% (DeepSeek-V4.1-Flash) to 16% faster,
and decode changed by −1.9% (DeepSeek-V4.1-Flash) to +10.8% (Qwen3.6-35B-A3B); those prompt copies
now run on 16 blocks there. This repository has no Windows or WSL2 host:
`ninfer_qwen4_exp_hybrid_experts_test`,
`ninfer_qwen4_exp_expert_misses_test` and `ninfer_expert_delivery_test` run both forms on Linux and
only the kernel under WDDM, where a contributor ran the second on an RTX 4090 D, and Edge0-145B
with host experts served there with CUDA Graphs. Inkling 2 ran under Windows 11 in a
[field report](https://iamwavecut.github.io/ninfer-all/docs/performance/field-reports.html#rtx-3070-ti-windows-11) with eager passes, before its
delivery copied with the kernel. With the kernel's copies, Windows 11 users reported Inkling 2
with host experts serving with CUDA Graphs on two RTX 5060 Ti, and the stall watch ending the
first graph replays of Inkling 2 (`ninfer_bench`, host experts, an RTX 5070) and the CUDA Graphs'
warm-up of DeepSeek-V4.1-Flash (disk experts, DSpark, an RTX 5070 Ti) (#444, #357), which is why
those placements decode eagerly there by default. The [stall message](https://iamwavecut.github.io/ninfer-all/docs/memory.html#device-stall-watch)
names the step of each delivery's request and how it copies, and the Engine-ready log the driver
model and Windows' hardware-accelerated GPU scheduling.
A process started
by a low-priority parent (a Task Scheduler task at its default priority, a service, some IDE
terminals) inherits I/O priority Low, and Windows throttles its reads; the Engine raises such a
priority to normal before it reads the artifact and logs that it did, or warns when Windows refuses
(`ninfer_io_priority_test`; not run on a Windows host). At startup it also opts out of Windows
EcoQoS (`SetProcessInformation(ProcessPowerThrottling)` for execution speed and timer resolution),
opens artifact files with `FILE_FLAG_OVERLAPPED` using a per-thread reusable event so concurrent
reads never serialize on the kernel file-object lock or allocate an event per call, and warns when
DXGI (or WSL2 `/dev/dxg`) reports dedicated VRAM usage above the WDDM local budget.
The [Flash-Next expert cache](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache)
uses this budget when it grows, and the other families' host and disk experts size their layer
banks and automatic expert caches (and grow an elastic cache) in no more of it than the budget
less the process's use leaves, on each GPU of expert parallelism. An overrun puts allocations at
risk of eviction.
Set process affinity before startup. The CPU expert pool selects an allowed logical CPU
per physical core in the caller's processor group, with faster cores first.

The Windows-only
build option, untested:

| option | effect |
|---|---|
| `NINFER_DIRECTSTORAGE=ON` | fetches the DirectStorage 1.3 runtime and offers `--disk-kv-directstorage` for disk-tier restores |

The other build options are in the [Linux guide](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#build-options).

## Run

`scripts\download-model.bat qwen38-27b` fetches the pinned official Qwen3.8-27B artifact and checks
its size and SHA-256, and `scripts\run.bat qwen38-27b` serves it with the measured profile; the
profiles and their overrides are in [launcher profiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html). Every key
of `scripts\model-catalog.txt` (`download-model.bat --list`) downloads the same way with what it
needs, and `run.bat` serves any of its models with its file in `configs\`, options after `--`
going to the server. Any other artifact starts with
`ninfer-serve.exe` and the flags the [launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) give for it, on the command line
or from their file in `configs\`, for example:

```powershell
.\build-ninja\apps\ninfer-serve.exe models\qwen3_8_27b.ninfer --model-id qwen3.8-27b `
  --max-context 131072 --kv-capacity 131072 --kv-dtype rk8v4 --gdn-state-fp16 `
  --spec mtp --draft-tokens 3
.\build-ninja\apps\ninfer-serve.exe --config configs\qwen3.8-27b-dflash2.ini
```

`--kv-capacity auto` sizes the KV pool from the memory left after startup but keeps 1 GiB free;
on a 24 GB card that serves a desktop, an explicit capacity is easier to predict. The
[HTTP serving guide](https://iamwavecut.github.io/ninfer-all/docs/serving.html) and `ninfer-serve.exe --help` cover every option.

## Release archive

The `Native release` workflow builds two single-CUDA x64 packages with VS 2022 and Ninja, then assembles a universal package:

| Toolkit | Device images available to each executable |
|---|---|
| CUDA 12.9.2 | `60;61;70;75;80;86;89` (Pascal through Ada) |
| CUDA 13.4.3 | `75;80;86;89;120a` (Turing through consumer Blackwell) |

Each Toolkit uses up to eight object jobs, depending on the affected sources. The backend
supports the full architecture set above. Individual kernels need images only for the cards
that can launch them. Jobs checkpoint separate HF cache families. A final job restores them,
links the executables and verifies the package. At most eight object jobs run together across
both Toolkits. Each runner uses two compiler processes with two nvcc optimization threads each,
to limit the memory pressure observed on the four-CPU Windows runners. This does not establish
a bound on compilation time for the largest individual source files.

Release builds set `NINFER_CUDA_PTX=OFF`: their objects hold machine code only, and the packages
run on the cards their launchers list. Local builds embed PTX by default
([build system](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#builds-of-several-architectures)).

The workflow also sets `NINFER_WINDOWS_KERNEL_DLL=ON`: the GGML kernels and the INT8-family
small-T attention units reside in `ninfer_kernels.dll` inside the selected backend directory.
The DLL carries the same architecture set. The split keeps every PE image within
what Windows loads: the loader refuses an image whose `SizeOfImage` exceeds `0x77000000`
(1904 MiB) with error 193, although the linker accepts up to 2 GiB. In the CUDA 12.9 runtime DLL
of revision `7a89828a3`, the attention units held 1068 of the 1841 MiB of device code. The DLL
uses the existing function-only GGML bridge, exports only the attention units' launch
instantiations, and is staged for apps, the product benchmark and tests. Local builds default to
the static libraries. The packager checks device images in the kernel DLL and the shared runtime
DLL.

A push to `master` that starts a release cancels the previous release build. That build saves its
completed objects for the next run. Feature branches build
only through a manual run, which builds the packages without publication by default. Select
`publish` on `master` to publish. Both final Windows and both final Linux jobs must pass before
publication. The workflow creates a `YYYY-MM-DD.N` release for the source revision,
then marks it **latest** after checking every uploaded asset. Earlier releases remain available
with their original assets. See [release process](https://iamwavecut.github.io/ninfer-all/docs/maintainer/release-process.html).

For a local build, `scripts\package-release.ps1` (or `.\scripts\build.ps1 -Package`) derives the
Toolkit and device images from `CMakeCache.txt`. It requires `cuobjdump` in that Toolkit and `7z`
on `PATH` and `NINFER_SHARED_RUNTIME=ON` in the build. It packages all six command EXEs, their runtime DLLs,
licences and launchers into `.7z.001` volumes of at most 1900 MiB. Download every volume of one
package into the same folder and extract the first with 7-Zip. Keep the backend subdirectories intact.

`BUILD-INFO.json` records the version, source revision, source modifications, CUDA version and device
images. Archive names use the platform, CUDA version, GPU architectures and 12-character source commit,
for example `ninfer-windows-x64-cuda13.4-sm75-80-86-89-120a-0123456789ab.7z.001`.

The previous static-EXE layout produced CUDA 13.4 executables of about 1.95 GB each, plus a 313 MB
GGML DLL. Its package was 6.73 GB unpacked and 6.37 GB archived. The shared-runtime layout removes
this duplication between commands. Its actual linked sizes and GPU behavior still require native
validation. The packager reads each device module's `SizeOfImage` and rejects one above
`0x77000000`. Archive splitting only addresses GitHub's asset limit.

The universal name is `ninfer-windows-x64-cuda12.9-13.4-<commit12>`. Each small EXE chooses one backend
from `backends/cuda12/` and `backends/cuda13/`. Use `--cuda-backend auto|12|13` to override selection.
`--help` and `--version` need no driver. See the [release process](https://iamwavecut.github.io/ninfer-all/docs/maintainer/release-process.html)
for selection, cache and verification details. A successful startup check does not establish GPU
correctness or throughput.
