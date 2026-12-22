# Build NInfer-3090 on Windows with the toolchain this project actually needs.
#
# Three things are not the defaults on a typical machine, and getting any of them wrong produces
# an error that does not name the real cause:
#
#   MSVC 14.4x from VS 2022 BuildTools. VS 2026 ships MSVC 14.50 (_MSC_VER 1950), which CUDA
#   12.8's host_config.h rejects outright - it accepts 1910-1949. If a VS 2026 cl.exe wins on
#   PATH you get a wall of host_config errors that say nothing about the compiler version.
#
#   CUDA 12.8, forced through CUDACXX. If an older toolkit is also installed it is picked up from
#   PATH instead and the configure step fails the CMakeLists version guard.
#
#   The Ninja generator. MSBuild's CUDA integration needs CUDA_PATH_V12_8, which the CUDA
#   installer does not always set; without it CudaToolkitDir resolves empty and every .cu fails.
#
# Running this from a plain PowerShell prompt is fine: it imports the BuildTools environment
# itself rather than requiring a Developer Prompt.
#
#   .\scripts\build.ps1                  configure + build into build-ninja
#   .\scripts\build.ps1 -Test            ... then run the test suite
#   .\scripts\build.ps1 -Package         ... then build the release archive for this source commit
#   .\scripts\build.ps1 -Benchmarks      ... include bench\ (implied by -Package)
#   .\scripts\build.ps1 -Clean           delete the build directory first
#   .\scripts\build.ps1 -Target ninfer-serve
[CmdletBinding()]
param(
    [switch]$Test,
    [switch]$Package,
    [switch]$Clean,
    [switch]$Benchmarks,
    [string]$Target,
    [string]$BuildDir,
    [ValidateSet('60', '61', '70', '75', '80', '86', '89')][string]$Arch = '86'
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = Join-Path $RepoRoot 'build-ninja' }

# The packager ships bench\ninfer_bench.exe alongside the CLI and the server, but
# benchmarks are an opt-in subdirectory (NINFER_BUILD_BENCHMARKS defaults to OFF). Configuring
# without them and then packaging fails late, after the whole tree has been built, with
# "Missing release product: ...\bench\ninfer_bench.exe" - so make -Package imply the option rather
# than leaving the two settings to be kept consistent by hand.
$BuildBenchmarks = $Benchmarks -or $Package

# --- locate the toolchain ---------------------------------------------------------------------

$VcVarsCandidates = @(
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat'
)
$VcVars = $VcVarsCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $VcVars) {
    throw @"
No Visual Studio 2022 x64 build environment found. Looked in:
$($VcVarsCandidates -join "`n")
Install "Desktop development with C++" from VS 2022 Build Tools. VS 2026 will not work: its
MSVC 14.50 is rejected by CUDA 12.8.
"@
}

$CudaCandidates = @(
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe',
    'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe'
)
$Nvcc = $CudaCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $Nvcc) {
    throw @"
No CUDA 12.8+ toolkit found. Looked in:
$($CudaCandidates -join "`n")
CMakeLists requires CUDA >= 12.8. Set CUDACXX yourself if your toolkit lives elsewhere.
"@
}

# vcvars64.bat only exports into its own cmd process, so run it and copy the result back. It
# selects toolset 14.44 (MSVC 19.44), the oldest qualified compiler, also where the installation's
# default toolset is older: cl 19.38 miscompiles core::wide_add at /O2.
Write-Host "toolchain: $VcVars"
Write-Host "toolchain: $Nvcc"
$VcVarsOutput = cmd /c "`"$VcVars`" -vcvars_ver=14.44 >nul 2>&1 && set"
if ($LASTEXITCODE -ne 0) {
    throw @"
$VcVars could not select MSVC toolset 14.44 (MSVC 19.44), the oldest qualified compiler.
Update Visual Studio 2022 to 17.14, or install its 14.44 build tools in the Visual Studio Installer.
"@
}
$VcVarsOutput | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}
$env:CUDACXX = $Nvcc

$cl = (Get-Command cl.exe -ErrorAction SilentlyContinue)
if ($cl) { Write-Host "toolchain: $($cl.Source)" }

# --- configure and build ----------------------------------------------------------------------

if ($Clean -and (Test-Path -LiteralPath $BuildDir)) {
    Write-Host "removing $BuildDir"
    Remove-Item -LiteralPath $BuildDir -Recurse -Force
}

Push-Location $RepoRoot
try {
    # Quote the -D arguments: PowerShell does not reliably expand a variable inside a bare token
    # that begins with "-D", and cmake then sees the literal "$Arch".
    $RuntimeOption = if ($Package) { 'ON' } else { 'OFF' }
    $BenchmarksOption = if ($BuildBenchmarks) { 'ON' } else { 'OFF' }
    # The build compiles Mbed TLS from its pinned release archive (cmake/MediaSources.cmake).
    cmake '-DNINFER_MEDIA_SOURCES_DIR=third_party/media-sources' '-DNINFER_MEDIA_SOURCES_ONLY=MBEDTLS' `
          -P cmake/FetchMediaSources.cmake
    if ($LASTEXITCODE -ne 0) { throw "fetching the Mbed TLS release failed ($LASTEXITCODE)" }
    cmake -S . -B $BuildDir -G Ninja '-DCMAKE_BUILD_TYPE=Release' "-DCMAKE_CUDA_ARCHITECTURES=$Arch" `
          "-DNINFER_BUILD_BENCHMARKS=$BenchmarksOption" "-DNINFER_SHARED_RUNTIME=$RuntimeOption"
    if ($LASTEXITCODE -ne 0) { throw "configure failed ($LASTEXITCODE)" }

    $buildArgs = @('--build', $BuildDir)
    if ($Target) { $buildArgs += @('--target', $Target) }
    cmake @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }

    if ($Test) {
        # One GPU, so keep the parallelism low: unrelated CUDA tests contend for memory and
        # produce failures that do not reproduce when the test is run on its own.
        ctest --test-dir $BuildDir -j2 --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw "tests failed ($LASTEXITCODE)" }
    }

    if ($Package) {
        $packager = Join-Path $PSScriptRoot 'package-release.ps1'
        # The packager defaults to build-ninja\; point it at the tree we actually built, so
        # -BuildDir and -Package agree. build.sh already does this for the Linux packager.
        $PreviousBuildRoot = $env:NINFER_BUILD_ROOT
        $env:NINFER_BUILD_ROOT = $BuildDir
        try {
            & $packager
            if ($LASTEXITCODE -ne 0) { throw "packaging failed ($LASTEXITCODE)" }
        } finally {
            $env:NINFER_BUILD_ROOT = $PreviousBuildRoot
        }
    }
} finally {
    Pop-Location
}

Write-Host ''
Write-Host "built into $BuildDir"
Write-Host "  server : $(Join-Path $BuildDir 'apps\ninfer-serve.exe')"
Write-Host "  cli    : $(Join-Path $BuildDir 'apps\ninfer.exe')"
