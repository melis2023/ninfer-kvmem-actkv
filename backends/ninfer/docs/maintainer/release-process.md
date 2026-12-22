# Cutting a release

The [Native release](../../.github/workflows/native-release.yml) workflow builds Windows x64
executables and Debian 13 x64 binaries. As soon as both final Linux jobs succeed, its `containers`
job calls [Container image](../../.github/workflows/docker.yml) to package their archives without
compilation. This dependency excludes Windows and native release publication. A Windows failure
therefore does not block Docker. A failed or cancelled Linux job prevents both Docker variants.
CI builds every target and runs CTest for the same two multiarch CUDA configurations.

## Container publication

| Toolkit | Floating tag | Commit tag | NInfer architectures |
|---|---|---|---|
| CUDA 12.9.2 | `cuda12.9` | `cuda12.9-<commit12>` | `60;61;70;75;80;86;89` |
| CUDA 13.4.3 | `cuda13.4` | `cuda13.4-<commit12>` | `75;80;86;89;120a` |

Both images use Debian 13 and the binaries and CUDA runtime libraries from the calling native run.
The reusable workflow downloads artifacts from that run and checks out its exact commit. It needs
no dispatch token or separate workflow-completion event. Only an admitted release calls the packaging workflow.
The handoff verifies volume checksums, packaged files, full source revision, CUDA version and the
complete architecture list. Each image keeps its device images in the shared backend runtime.
`commit12` is the first 12 hexadecimal characters of the source SHA.

The matrix publishes commit tags first. Only after both jobs succeed does promotion update the
floating CUDA tags, checking for newer release inputs on master before each update. Registry tag updates are
separate operations: cancellation, a newer commit or registry failure can leave them temporarily
pointing to different revisions. Use both commit tags when the same revision is required.
A failed matrix does not promote either tag. Each variant reuses its previous image's inline
BuildKit cache. Native artifact jobs save the native compiler caches; CI reads them and saves only
its own family.

The pipeline no longer updates `latest`, `multi`, version-only or `sha-…` tags. Existing registry
images are not deleted. The old latest-based pruning policy is removed because it cannot retain
both CUDA families safely; registry storage grows with published commit images until a separate
retention policy is configured. Manual native test runs build both images locally without pushing.
Publishing is enabled for master pushes, or for a manual master run with `publish: true`.

## Native publication

Each platform builds two variants from the same source commit:

| Toolkit | Device images |
| --- | --- |
| CUDA 12.9.2 | `60;61;70;75;80;86;89` |
| CUDA 13.4.3 | `75;80;86;89;120a` |

These are the latest CUDA 12 and 13 releases in the
[NVIDIA archive](https://developer.nvidia.com/cuda-toolkit-archive), checked on 20 October 2026.
Pascal and Volta require CUDA 12. This project's Blackwell kernels require CUDA 13.1 or newer except 13.2.0 and 13.2.1.
Windows uses the official NVIDIA network installer, VS 2022, Ninja and pinned vcpkg libraries.
It imports `vcvars64.bat`; setup-msbuild alone does not provide the compiler environment.
Linux uses Debian 13. CUDA 13 uses NVIDIA's exact Debian 13 Toolkit metapackage. CUDA 12 uses
NVIDIA's official runfile installer, with only the Toolkit selected. Debian 13 rejects the SHA-1
binding in NVIDIA's Debian 12 APT key; the workflow does not relax signature verification.
[Linux build environments](../../.github/workflows/linux-toolchain.yml) builds one GHCR image per
Toolkit on master when the inputs change. Its tag includes a hash of the Dockerfile, installers,
patches, media versions and build options. Hosted CI and native jobs use the matching image with
the Toolkit, build tools, ccache and static FFmpeg, dav1d and Mbed TLS libraries. The image retains
the pinned source archives for licensing and packaging. Publication runs independently of the
release. Forks look up the public images anonymously. Temporary runners and jobs without a
matching image use the Debian installer and build the libraries from the archives that `cmake/MediaSources.cmake` pins. Windows builds only
Mbed TLS from these archives. CUDA 12.9 also needs matching
`noexcept(true)` declarations for `sinpi`, `cospi`, `sinpif` and `cospif` with glibc 2.41.
A version-guarded script patches those declarations and inline helper signatures, without changing
function bodies. `BUILD-INFO.json` records the patch. The pre-build probe compiles CUDA headers
through both host C++ and nvcc before testing cache reuse.
Compilation needs no GPU. Driver installation is not part of either build.

Before any compilation, a run that will publish allocates its release tag `YYYY-MM-DD.N` (UTC date
and daily build number; a retry of an already released revision gets that release's tag) and passes
it to every build as `NINFER_VERSION`. The binaries report it as their version (`ninfer-serve
--version`, [server version](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#server-version)), and the packagers refuse a build that
reports another tag. A run that will not publish builds `untagged` binaries.

1. Compile release products with `NINFER_SHARED_RUNTIME=ON`. Six small command executables load
   one private runtime per CUDA family. Windows also keeps the GGML and INT8 small-T attention
   kernels in a kernel DLL, so that no PE image exceeds the loader's `0x77000000` bytes.
   Component archives remain the compile owners. Linux compiles them as PIC for the shared runtime.
2. Check every requested architecture with `cuobjdump`. Run executable `--help` checks.
   Windows clears developer directories from `PATH`. Linux checks the dynamic library closure
   and uses a temporary CUDA driver stub, which is never packaged.
3. Package checksums, source metadata, launchers and licences. Windows includes runtime DLLs.
   Linux includes the CUDA runtime libraries and their EULA, records the required system packages,
   and includes a Dockerfile that installs those packages and copies the prebuilt binaries.
4. Use `tar.zst` (`zstd -9 -T4`) on Linux and 7-Zip on Windows. Test the archives and split
   them into volumes no larger than 1900 MiB. Actions transfers the packages between runners.
   Manual builds without publication keep the requested packages for seven days. Names are `ninfer-<os>-x64-cuda<major.minor>-sm<arches>-<commit12>`;
   `BUILD-INFO.json` records the version, which is not part of the name.
5. Assemble one universal package per OS from the two verified single-CUDA archives. Require matching
   source revisions, command sets, metadata and checksums. No compilation occurs in these jobs.
   Universal names are `ninfer-<os>-x64-cuda12.9-13.4-<commit12>`. Docker continues to use single-CUDA archives.
6. After all four builds and both assembly jobs pass, validate all six manifests, check that the
   tag the binaries report is still this revision's (its draft, or a number no release or Git tag
   has taken since), create a draft under that tag, upload assets, and compare their remote SHA-256 digests and sizes.
   The publisher generates the release description with `.github/scripts/render-native-release-notes.py`.
   It lists all six package choices, their platforms and CUDA backends, exact part filenames and links,
   checksum manifests, part counts, compressed download totals and extraction commands. Counts and sizes
   come from the verified manifests and archive files. Draft retries refresh this guide when publishing.
   A retry finds its draft by the full source revision and keeps its original date/number. Numbers are
   reserved by both drafts and existing Git tags. Creation returns the draft ID directly, without a
   read-after-write lookup through the release list.
7. Publish and mark latest only while `master` contains the built revision and has the same release inputs.
   A superseded build can leave an unpublished draft.

After an automatic run succeeds or is cancelled, Build cache retention removes the six temporary
packages from that run once all consumers have stopped, including Docker. It also removes them
after a successful manual publication. If a job fails, retry it within one day of the upload.
After that, rerun the full build to recreate its inputs. Cleanup checks the run attempt and
leaves releases, compiler caches and HF backups intact.

The publisher keeps all published releases, tags and assets. A retry can repair an unfinished
draft for the same commit. It never replaces a published asset. The initial local checksum pass
records the sizes and digests for comparison with the uploaded files. After publication the
publisher verifies the latest release ID, tag, revision, publication state and complete asset
inventory against the verified draft.

If a push returns `master` to an already published commit, a rebuild can produce different bytes
or a different number of archive parts. The publisher checks the rebuilt files locally. It checks
the existing release separately by ID, tag, revision and publication state. It downloads only
the six published checksum manifests, checks their sizes and SHA-256 digests, and compares their
part lists and checksums with the asset inventory and digests reported by GitHub. A missing,
extra or mismatched asset fails the check. The retry leaves the assets and the latest tag intact.
An older published release stays available on its own tag.
Legacy `native-<commit12>` releases remain valid retry targets; new releases use `YYYY-MM-DD.N`.
Archive filenames still identify their full source through `<commit12>` and `BUILD-INFO.json`.

[Master changes](../../.github/workflows/master.yml) compares the trees before and after each push.
It calls CI for the checks selected by direct changes. Merged PRs keep their own CI, including
checks still running at merge time. For mixed pushes, the router checks each first-parent commit
against the merged PRs that GitHub associates with it. A branch rewrite checks the net diff. A merged Dockerfile change publishes the CI toolchain image
when its stage has a new content tag.

A push that changes product sources, compiler inputs or shipped files starts Native release.
This includes the model catalog, chat presets and launchers, launch configs and archive READMEs. A guide,
test or CI control change alone leaves the running release and publishers alone. After admission,
the diff from the published release selects the object jobs, including any earlier unpublished
code. Package-only changes use the aggregate object cache for the package jobs. A newer admitted
release supersedes the older one. Release assets and image labels identify the exact revision built.

In **Actions → Native release → Run workflow**, publication defaults to off. Enable `publish` on
`master` to publish a manual build. Feature branches can run manual builds.
A superseded upload can leave an unpublished draft; it cannot replace the current release.

## Portable runtime boundary

`cmake/NinferRuntime.cmake` links the command objects and their static component dependencies into
`ninfer-runtime.dll` or `libninfer-runtime.so`. The private C boundary exposes command dispatch and
a build-ID check. It exports no C++ SDK. Allocation, Engine objects and exceptions stay inside the
runtime. Existing CUDA compile owners remain intact. No whole-archive linkage is used.

The launcher imports no CUDA library. It reads the selected device ordinals through the Driver API,
then checks the available backend's generated `architectures.txt` and minimum Driver API family.
CUDA 12 requires API 12.0 and CUDA 13 requires API 13.0. Selection prefers CUDA 13 on overlapping
architectures. `--cuda-backend auto|12|13` overrides the choice. The launcher never loads a second
backend after the first one fails. One process cannot mix a Pascal/Volta-only and Blackwell-only backend.
Router mode reads the existing model catalog and checks the union of its GPU ordinals, respecting
command-line precedence over presets. The n-gram profiler is a CPU command and does not query GPU
compatibility. Persisted prefix caches identify the module that owns inference code, including its
backend directory, file size and modification time, rather than the small launcher.

The packagers capture real command help into `help/`. Shipped `--help` and `--version` need no
backend or driver. CI validates architecture images in the runtime modules, dependency closure,
startup and archive contents. These checks do not qualify GPU execution or performance.
The shared runtime changes Linux archives to PIC, so affected objects need an initial rebuild.
Existing HF snapshots remain available. Windows keeps the original CUDA object compile owners.

## Build caches

Hosted Linux and Windows builds use up to eight object jobs per Toolkit. A final job per
Toolkit links, packages and saves the aggregate. On 12 November
2026 one hosted job per Toolkit compiled 16-18 of 41 invalidated attention units in its five
hours, while the eight Windows shards per Toolkit finished the same change in 2 hours 41 minutes.

The manual `Linux cache bootstrap` workflow runs the same reusable `native-linux.yml` job in one
piece (`phase: full`): it compiles, links and packages. Register two temporary Debian 13 x64 runners with label `ninfer-native-debian13`
and work directory `/__w` before dispatch. Each machine runs one CUDA variant at the hosted path
`/__w/ninfer-all/ninfer-all`. Both variants can compile and upload independently. The compiler
process limit is at most 32 and is reduced for the container's CPU quota, affinity and RAM limit.
The workflow supplies the existing bucket credential. Keep compiler versions and flags unchanged
to preserve cache compatibility. Remove the runner registrations and rentals after verifying the
archives and HF snapshots.

Native release's `linux_runner` input defaults to `configured`: Native release and CI's CUDA jobs
build Linux on the temporary runner while one with label `ninfer-native-debian13` is online, in one
job per Toolkit, and on GitHub-hosted runners in Debian 13 containers otherwise. Pull requests from
forks always use hosted runners. The workflows read the runner list with the secret
`NINFER_RUNNER_TOKEN`, a fine-grained token with read-only Administration access to this
repository (`.github/scripts/choose-linux-runner.py`). The repository variable
`NINFER_LINUX_RUNNER` is `auto` when unset and `github-hosted` keeps the hosted runners. Without the
secret only `ninfer-native-debian13` in the variable selects the temporary runner, and the jobs that
name its label then wait while no such runner is online: delete the variable before removing the
runner. One machine takes these jobs one after another at the hosted path, with up to 32
compilers each; the 12.9.2 Toolkit stays installed and patched between jobs. A second runner on the
same machine fails its jobs on the package manager's lock and the hosted path, so each runner needs
a machine of its own.

The bootstrap writes the aggregate `native-linux-cuda-<toolkit>-shared-v1` family, as the final
Linux job of Native release does. The next hosted shards start from it. The bootstrap keeps the
verified Linux backup in HF and skips the Actions package upload. Both artifact workflows
serialize writes per branch, Toolkit and family. This bootstrap does not cancel Windows jobs.

Linux native builds and CUDA CI set `LANG`, `LC_ALL` and `LC_CTYPE` to `C.UTF-8`.
Ccache hashes these variables separately, even when they select the same effective locale.
The explicit values keep rented runners and hosted containers compatible. Entries created with
different locale variables require one rebuild; the resulting entries can then be shared.

Manual runs can select `platforms: linux` or `windows` for a targeted build without publication.
After all Windows object shards have succeeded, select `platforms: windows` and
`windows_phase: package` to retry only the two final jobs. Set `windows_package_shards` to the
original shard count per Toolkit (default 8, or 0 for only the aggregate). Each final job verifies
the required HF snapshots and builds against the selected source revision before packaging. Missing snapshots fail restoration; changed inputs rebuild through ccache normally.
The default `windows_phase: full` builds the shards first.
Publication requires `platforms: all`; a `windows_phase: package` run with `platforms: all` and
`publish: true` builds Linux too and skips only the Windows shard jobs. A new native run on the
same branch cancels the running one, including its other platform.

Native Windows, Debian and CUDA CI use pinned ccache 4.14.2. Native release and its Linux artifact bootstrap write the native compiler
snapshots. Only Native release writes Windows vcpkg snapshots to the private HF bucket `WaveCut/ninfer-cache`, under `github-actions/v2/`.
`HF_BUILD_CACHE_TOKEN` has read/write access to this bucket only. Native jobs use it for snapshots.
CI receives it in its restore and save steps and in the build step's supervisor, which writes the
periodic checkpoints and starts the build without it. CI saves the family `ci-linux-cuda-<toolkit>-v1`
for the branch it builds: `master`, a `ci/` branch, or a pull request's head branch; the save command
rejects every other CI write (other branches, native families), and a pull request from a fork
receives no credential. Existing pod caches and model
files use separate prefixes and are not changed. The client is pinned to `huggingface_hub==1.17.0`.

Every bucket call of these scripts (`hf_client.py`) retries a transport error or an HTTP 408, 425,
429 or 5xx answer five times, after 5, 10, 20, 40 and 60 seconds; each call has its own budget,
so a success restores five retries for the next one. A missing file or another 4xx answer fails at
once. Retry messages include the HTTP status when available and omit the response text and URLs.

On Windows and Linux, object shards use `--warm-start` for the aggregate and their own snapshot.
If the service still returns a retryable status or the connection fails after the last retry, the
shard keeps verified entries and compiles missing objects locally. A cold build can take longer.
The shard records its baseline even when empty. Invalid credentials, a public bucket and corrupt
snapshots still fail the native restore. Uploads and required package restores remain mandatory.

The noninteractive Hub client disables progress bars before it loads
the SDK. Each successful cache save, restore or verified Linux backup prints one summary.
`quiet-upload-progress.cjs` removes per-chunk updates from GitHub artifact and cache transfers.
It combines the artifact size, ID, SHA-256 and download link into one line. Transfer retries
and failures remain visible.

CI uses Debian 13, the same official Toolkit installation, pinned ccache, Release flags, shared-runtime/PIC
settings, architecture sets and `build-release` directory as the Linux artifact build. The shared
configure script enables additional test targets for CI. Both CUDA variants compile all targets;
CTest runs without a GPU and device tests skip. Windows host checks also use the two complete
architecture sets. The objects only CI builds (tests, benchmarks, tools: 624 compiler misses per
run on 11 November 2026, 43-47 minutes per job) go into the CI family, which holds only the files
that differ from the native snapshot it restored: the restore records each native file's size
(`--baseline`), and the save leaves out every file still of that size (`--exclude-baseline`).
Result files are named by their content and a ccache manifest grows when it gains an entry, so a
file of the recorded size is still the native one, also after a hit renewed its time. A CI run
checkpoints the family every ten minutes and saves it when the run stops. A subsequent run reads
master's family and then the branch's own. CI objects never enter the native families.

After a same-repository PR merges into master, Build cache retention can copy each Toolkit's
completed CI delta into master's CI family. It checks on both master push and successful PR CI
completion, since either can occur first. Only the final save after a successful CTest records the
PR head. The job checks that head against the merged PR, verifies the archive size and SHA-256,
and preserves the source run ID so an older result cannot replace a newer snapshot.

Each native or CI variant has an 8 GiB local compiler-cache limit. It does not bound a restored
cache: snapshots omit ccache's counters, and a cleanup decides from the counters it finds before it
recalculates them. A native object shard, final native job or CI job whose build
finishes therefore evicts, before it saves, every entry that no compilation of the job used: a hit
renews an entry's modification time, and a restored entry keeps the one it was archived with. A
cancelled or failed build keeps the restored entries. On 7 November the master snapshot for CUDA
13.4.3 held 32.4 GiB in 25,842 files, of which its last build had used 3.46 GiB in 2,906; the hosted
CUDA 12.9.2 job ran out of disk space while it archived such a cache for upload. The first evicting
builds saved 3.4 and 3.5 GiB, and the next restores took 28 and 49 s instead of 3-4 minutes. The
Windows CUDA 12.9.2 aggregate held 31.7 GiB and each shard 5.5-7.7 GiB; the final job restores all
nine, which took 1,057-1,801 s of its 30-minute limit that day and timed out once. A cleanup of
such a cache to 8 GiB kept only 1.19 GiB of the used entries: ccache does not evict strictly by
age. A branch behind master compiles the objects master has since changed.
Each native platform/toolkit has its own family, with separate branch prefixes and one current
snapshot. CI reads the corresponding
`native-linux-cuda-<toolkit>-shared-v1` family. It takes the latest available verified snapshot without waiting
for an artifact build to finish. It tries its branch, then master; a PR starts from its target branch
and adds its own branch's snapshot when a Native release dispatch on that branch saved one.
CI checks the selected aggregate's eight shard manifests in a batch. It overlays verified, nonempty
snapshots from newer runs before recording the baseline. This includes work saved on cancellation.
An unavailable shard leaves the other objects usable. Ccache checks each compiler input as usual.

After a successful Linux package build on master, the job adds the available master CI objects
for tests and saves only ccache results and manifests in the GitHub Actions cache. The key covers
the Toolkit, build environment, CUDA sources, headers and CMake inputs. A fork reads this cache
without contacting the private bucket. CI also tries this cache if it cannot restore a native
snapshot. If no cache matches the inputs, CI tries the most recent cache for that Toolkit. These entries
share the repository cache budget with pip and vcpkg and can expire or be evicted. If both
sources miss, CI warns and still compiles and tests both variants.

For Linux compiler entries and Windows vcpkg archives, the job first checks for a completed
upload with matching inputs. Each new upload adds the run ID and attempt number to the key.
If a cancelled upload leaves its key reserved, the next attempt can save under its own key.
A renamed family reads its predecessor through `--fallback-family` until it has a snapshot of its
own; retention then removes the predecessor, which no longer receives writes.

Each platform uses up to eight object shards per Toolkit, each with a separate family:
`native-linux-cuda-<toolkit>-shared-v1-shard-<index>` and
`native-windows-cuda-<toolkit>-host-v2-shard-<index>`. A shard takes its objects from the compile
database of `ninfer`, `ninfer-serve` and `ninfer_bench` (`build-object-shard.py`). The objects that
`.github/scripts/object-weights.json` lists for the platform, those whose cold compile took at least
two minutes, go first, longest first, each to the shard with the least listed time; every other
object goes to the shard of its path hash, so a new source or archive needs no change there. After a
change adds or reshapes heavy units, download the `*-logs-*-objects-*` artifacts of a manual build
with `diagnostics` enabled that compiled them without cache hits and run
`python3.11 .github/scripts/object-weights.py .github/scripts/object-weights.json <directory>`. An
object the new list moves is in the aggregate that every shard restores first. A shard compiles no
object of another shard: after its build the script reads the Ninja log and fails when it finds
one. A generated source in a library target would cause that, because Ninja runs a target's custom
command after every library the target links and starts the target's objects after the command;
the embedded WebUI therefore compiles in its own library, `ninfer_webui_assets`. A shard restores the
aggregate first and records its files as the baseline, then its own snapshot; it saves, also in its
periodic checkpoints (`HF_CACHE_BASELINE`), only what differs from the aggregate. A finished shard
build keeps only the entries it used. The final job of each platform and Toolkit restores the
aggregate and every shard, links and packages the same multiarch executables, and saves the
aggregate, which then holds the entries of the whole build. The final job records the aggregate's
files as a baseline too, and a shard's copy replaces every file that still has its recorded size:
a hit in another build renews the aggregate's manifest without adding the current headers' entry.
Where shard snapshots hold the same file, the newer copy stays, and an old ccache manifest cannot
hide the entry its owner shard added.
Only Windows shard zero and the final job write the shared vcpkg family in HF. They always
merge its packages before a save. GitHub Actions also caches vcpkg binary archives by Windows
image version, MSVC toolset, CUDA Toolkit and dependency manifest. Any successful configure on
master can populate that cache. Other shards skip the HF download on a hit. Vcpkg still checks
each package ABI. Linux and Windows each run up to eight object jobs at once.

CI and Native release print a short failure report in the job log. To keep detailed logs for
seven days, run the workflow manually with `diagnostics` enabled. Docker skips the extra Buildx record.

Master's build of a merge also unpacks, after master's own snapshot of each family, the snapshot of
the branch it merged (`--merged-branch`, read from the subject
`Merge pull request #N from <owner>/<branch>`). A Native release dispatch that validated the branch
therefore leaves master warm, and a change that recompiles most units is compiled once. Retention keeps a merged or
deleted branch's compiler caches for a day after their last write.

Python dependency caches remain in Actions Cache, within the repository's free 10 GiB limit.
Docker publication downloads the compiled Linux archive from the same run after both final Linux
jobs succeed, checks its commit, CUDA version,
architecture set and checksums, and packages it without invoking a compiler or reading HF caches.
Local source Docker builds retain their BuildKit cache mounts.

Each final Linux job also uploads its archive volumes, checksum manifest and build metadata
to `WaveCut/ninfer-cache/native-artifacts/v2/iamwavecut/ninfer-all/<branch key>/<kind>/<run>/`,
where the branch key is the first 20 hexadecimal digits of the ref's SHA-256 and the kind is the
archive name without its commit. It downloads each uploaded file on the runner, checks SHA-256,
and publishes `COMPLETE.json` only after all checks pass. It then deletes the older backups of that
kind on that branch. This step allows sixty minutes for upload and download verification of the
multi-gigabyte archives. These private backups do not publish a GitHub release.

Ccache checks compiler content, source, headers and compilation flags before reusing an entry.
Depend mode hashes raw source and compiler-reported header dependencies, without falling back to
device-only preprocessing. The pre-build probe checks unchanged C++ and multiarch CUDA objects,
then verifies that changing host-only CUDA code or a host-only header causes a cache miss.
During compilation `run-cached-build.py` prints one line per minute with elapsed time, completed
objects, the last reported Ninja step and cache hits and misses. The object count includes
cache hits. Its total comes from a Ninja dry run or the shard manifest and spans all batches
in a shard. Ninja's `[done/total]` counts all steps in the current batch, including generation
and linking. If the object plan is unavailable, the line still shows Ninja progress.
The script records full counters, available RAM and free disk space
in `build-release/cache-progress.jsonl`. Compiler warnings and include traces stay in the log
files. The supervisor prints a short result on success and a bounded diagnostic on failure.
The optional diagnostics artifacts include `build-release/*.log` for the cache probes, configuration,
build, packaging and CTest steps that ran. With diagnostics enabled, universal jobs keep `universal-package.log`.

Successful compiler invocations commit their entries to local disk. During native artifact builds, the
supervisor uploads a snapshot every ten minutes after the previous upload completes. Windows
configuration also checkpoints completed vcpkg archives. Uploads run while compilation continues;
an entry that finishes after the snapshot starts is retained by a subsequent snapshot. Temporary
files and mutable cache statistics are excluded. A family holds one archive, named by its SHA-256,
and `snapshot.json`, which names the archive with its size and checksum. An upload writes the new
archive, publishes its manifest and then deletes the replaced archive. An unchanged archive is not
uploaded again. Readers verify the archive; a reader whose archive was replaced meanwhile follows
the new manifest. An interrupted upload leaves the previous manifest and archive in place. A
damaged current archive fails restoration instead of starting a native build cold.

After success, failure or ordinary cancellation, cleanup stops compiler work and saves completed
objects before packaging. Native builds stop after 300 minutes of compilation, or earlier at a
deadline set 330 minutes from the first job step. CUDA CI uses the same compilation limit and
deadline, reserving the remaining time for tests and diagnostics. The job limit is 350 minutes.
The supervisor exits with code 124 and leaves cleanup time; the hard step timeout is five minutes longer than its duration limit.
Cancellation first sends a console interrupt, with up to four seconds for the build parent to exit.
It then stops all remaining compiler descendants, even if that parent has already exited. POSIX
uses the retained process group; Windows uses a dedicated Job Object that owns the entire tree.
`Build workflow checks` tests cancellation on Windows and release tooling on Linux before native
compilation. It can also be dispatched separately without starting compilers or accessing HF.
Native save steps also run after a hard compilation-step timeout. A newer revision of a PR cancels its older CI. A newer admitted release cancels the older native
build. Cancelled jobs have three minutes for their save steps. The cache command
rejects writes from other workflows/jobs and prevents an older run from replacing snapshots already
saved by a newer run.

The final save has a twenty-minute limit after normal completion or failure. Cancellation reduces
that limit to three minutes within GitHub's five-minute cancellation window. A measured 6.2 GB
Linux snapshot took 183 seconds to upload on the bootstrap rental, excluding archive creation;
such a transfer does not fit the cancellation limit. Completed periodic snapshots remain available.
Runner
loss, force cancellation or a failed upload can lose work since the last completed checkpoint.
That interval can exceed ten minutes by the upload duration or by a failed checkpoint. An executing
compiler process itself cannot resume. Periodic checkpoint failures produce a warning and retry;
final-save failures fail the step. Retention, transfer duration and useful reuse must be measured
on the complete CUDA working set before claiming that every matrix job will finish.

Existing single-architecture Ubuntu pod caches (`ccache/`, [pods](https://iamwavecut.github.io/ninfer-all/scripts/pods/))
are not assumed compatible with Debian multiarch builds.

### Retention

The bucket keeps the current caches of master and of branches in progress, and the newest Linux
artifact backup of each kind on each of them.
[Build cache retention](../../.github/workflows/build-cache-retention.yml) runs
`hf-build-cache.py prune` after every push to master, after a branch deletion and daily. It lists
the branches that have commits master lacks and deletes, under `github-actions/` and
`native-artifacts/`:

- every cache and backup of a branch that master contains or that no longer exists, so a merge
  removes the branch's state;
- every cache and backup of a branch without a write for three days;
- on a kept branch, master included, a family or artifact kind whose last write is three days
  older than the branch's newest write: a renamed family or retired Toolkit receives no writes;
- an earlier layout of these areas three days after its last write.

While master receives no builds, its families stay. Squash-merged branches stay until they are
deleted or idle for three days. Manual dispatch accepts `dry_run` to print the plan. Outside
GitHub Actions a maintainer can run the same command with a local token; inside it, only this
workflow on master may delete. Pod caches, model files and other prefixes are not managed.

## Local packaging

Both packagers read CUDA and architecture labels from the configured build tree. Set
`NINFER_BUILD_ROOT` to that tree. Build release products with benchmarks enabled. Linux accepts
separate CLI/server binaries or `NINFER_MULTICALL=ON`; CI uses the latter. Run
`scripts/package-release.sh` on the Linux build host, or `scripts\package-release.ps1` on Windows.
`BUILD-INFO.json` records the version the build's binaries report, which is not part of the archive
name. Modified local sources add `-dirty`; CI rejects them.
Linux packaging needs Python 3.11, `strip`, `patchelf`, `ldd`, `dpkg-query`, `tar` and the build's CUDA Toolkit.
The runtime Dockerfile is included only when packaging a Debian 13 build.

## Gotchas

**Always pass `-R iamwavecut/ninfer-all` to `gh`.** The checkout also has the `upstream` and
`ashalliants` remotes, and `gh` without `-R` may resolve to another fork.

**Windows executables import cuBLAS, and the archive must carry it.** The cuBLAS prefill route makes
every executable import `cublas64_<major>.dll` (which imports `cublasLt64_<major>.dll`), so a machine without
the CUDA Toolkit cannot start any of them (`0xC0000135`), even when `--prefill-cublas` is never used.
`package-release.ps1` copies both DLLs from the build compiler's Toolkit and refuses to produce an archive whose
executables do not start with only Windows on `PATH`. Do not weaken that check.

**Redistributing NVIDIA's DLLs has conditions.** The CUDA Toolkit EULA (Attachment A) lists the
cuBLAS DLLs as redistributable. The grant requires that the application has material functionality
of its own, that the DLLs are used only by it, and that the distribution terms are consistent with
the EULA and protect NVIDIA's rights. The packager therefore ships the toolkit's `EULA.txt` as
`NVIDIA-CUDA-EULA.txt`, and the archive README names the two DLLs as NVIDIA's, outside the
project's Apache-2.0 licence. Re-read the EULA of the toolkit that builds a release.

**Linux links glibc dynamically, cuBLAS, the CUDA runtime and FFmpeg statically.** The EULA's
Attachment A lists the static cuBLAS and CUDA runtime libraries as redistributable on Linux. The
release build sets `NINFER_STATIC_CUDA_LIBS=ON` with `NINFER_CUDA_PTX=OFF`, and CMake links reduced
copies of the cuBLAS archives (`cmake/Dependencies.cmake`). `cmake/cublas_cards.py` first leaves out
the objects that serve only cards without a build (H100, H200, B200 and B300, and the RTX 50 series
and RTX PRO Blackwell in the CUDA 12.9 package): kernel binaries, and kernels that cuBLASLt reaches
through tables. `nvprune` then removes the PTX and the other architectures' code from the rest. No
object file is edited, so 41 MiB (CUDA 13.4) and 62 MiB (12.9) of data for those cards stay inside
objects that every card needs. The link finds an empty binary or a function that ends the process
with a message in place of each absent symbol. cuBLAS takes about 209 MiB of the compressed CUDA
13.4 package; NVIDIA's shared libraries take 419 MiB. On a Tesla V100, RTX 2080 Ti, A100, A40, RTX
4090 and RTX PRO 6000 Blackwell Server Edition, 216 matrix products in the forms NInfer uses gave
the same bits with the full and the reduced archives.

The packager checks the executable loader path and ships NVIDIA's EULA. It lists system libraries'
Debian packages in `packages/multi.txt`; the runtime Dockerfile installs those without adding a CUDA
APT repository. An unowned system library, an unresolved dependency or a shared FFmpeg or dav1d
library fails packaging. FFmpeg's LGPL allows a static copy when the user can relink a modified one:
the archive carries the exact FFmpeg and dav1d release archives in `sources/` with their licence
texts, and `BUILD-INFO.json` records their digests and options beside the NInfer source revision.
Both CUDA packages of a universal archive must link the same releases.

**Asset sizes.** Every executable links every device image. Native packages use 1900 MiB archive
volumes to remain below GitHub's 2 GiB asset limit. This does not remove MSVC's linked-image limit
or the hosted runner's memory and build-time limits. All three CUDA 13.4 Windows executables
exceeded the linker limit after PTX pruning; see the kernel DLL change and validation record above.

**Smoke-test the launcher default on the real card.** A desktop holding 2-3 GiB of a 24 GB card
refuses the default DFlash2 profile, both on the engine's runtime reservation and, on Windows, on
pinned host state. `run.{sh,bat}` step down by themselves when startup is refused for lack of GPU
memory ([launcher profiles](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html)). Start the launcher with nothing overridden and
confirm it serves a request.

## Checks before publishing

- `scripts/check-linux-scripts.sh` passes.
- Every package: files match the inner `SHA256SUMS.txt`, and the outer checksum manifest verifies.
- Windows: all six command executables start with only Windows on `PATH`.
- Linux: a fresh unpack runs `./ninfer-serve --help` and `./run.sh --help`.
- The default launcher profile starts and serves a chat completion on a real 24 GB card.

## Documentation

[Published guides](https://iamwavecut.github.io/ninfer-all/docs/) · [Navigation](../../site/.vitepress/navigation.mjs)

The [Documentation workflow](../../.github/workflows/docs.yml) checks the generated diagrams,
builds the site and checks internal links on every pull request, including drafts and code-only
changes. Only a deployment from master uploads the site. Build cache retention removes the
Pages artifact after success or cancellation. A failed deployment can retry it for one day.

On `master`, changes to Markdown, `CHANGELOG`, `docs/`, the site, its workflow or the inputs to
the diagrams trigger a build and publication to GitHub Pages. A manual run builds any selected
ref. Only `master` can publish. Site updates run independently of native releases.
See [local checks](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html#documentation-describes-the-current-state).

## CI change scopes

`.github/scripts/build-inputs.sh` and `change_scopes.py` select individual CI jobs. Empty PRs and ordinary
documentation PRs run the short change detector and skip the check/build jobs. Python tooling,
shell syntax, launcher behavior, calculator tests and release tools have separate scopes. C++/CUDA
test changes run CI compilation without repackaging native binaries. When only test translation
units changed, both Windows Toolkits check the test sources with one job each. A product, header
or build system change, a PR stack or a manual run uses all three parts per Toolkit.
Runtime/package input changes
can rebuild native packages without repeating the independent CI CUDA build. Missing comparison
metadata fails the decision job without admitting builds. Manual dispatch explicitly enables every
scope and supports an initial build before a published comparison revision exists.

The native release compares the checkout with the published release. `object_shards` in
`change_scopes.py` follows includes to estimate compiler-seconds. It uses Linux Ninja timings
from `host-weights.json` for host sources and their median for unmeasured units. Each affected
CUDA unit costs the larger platform estimate in `object-weights.json`, or 120 seconds if unlisted.
Regenerate the estimates with `--host-output .github/scripts/host-weights.json` on the
`object-weights.py` command above. These thresholds guide scheduling, not cache validity.
Up to 480 seconds the package jobs compile the changes over the required aggregate. Through
960 seconds each Toolkit uses two shards, through 1920 four, and above that eight. Unresolved
CUDA headers, CUDA templates, build definitions, third-party changes and manual full builds use
eight. The final package jobs always build every release target.

CI still has a separate CUDA compilation/CTest matrix when its compiled inputs change. Moving CTest
into the native build tree to compile once is a separate, unimplemented change.
