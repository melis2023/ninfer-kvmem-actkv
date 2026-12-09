@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B UD-IQ4_XS MTP (128K, spec mtp)

REM Tested with this source build; fall back to the worker's own exe.
set "BIN=%~dp0"
set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"
if not exist "%EXE%" set "EXE=%BIN%ninfer-serve.exe"

REM UD-IQ4_XS model, with Vision/MTP; MTP drafts through its own block.
set "MODEL=I:\model\q4km\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.ninfer"

REM The IQ4_NL n-gram table is the one this model names.
set "NGRAM=I:\model\q4km\q4-ngram.ninfer"

REM 128K keeps the 16 GB card off its WDDM budget; 7800 MiB of expert cache
REM leaves ~900 MiB free. Host KV stays small: 8 GiB of pinned memory starves
REM the host experts on a 32 GB machine (prefill 1.15k -> 1.81k with 2048).
set "CTX=262144"
set "CACHE=7800"
set "HOSTKV=2048"
set "PREFILL=2048"
set "PORT=8080"
set "API_KEY=sk123"

if not exist "%EXE%" (
    echo ERROR: server missing: "%EXE%"
    pause
    exit /b 2
)
if not exist "%MODEL%" (
    echo ERROR: model missing: "%MODEL%"
    pause
    exit /b 2
)
if not exist "%NGRAM%" (
    echo ERROR: n-gram table missing: "%NGRAM%"
    pause
    exit /b 2
)

cd /d "%~dp0"

"%EXE%" ^
  "%MODEL%" ^
  --host 127.0.0.1 --port %PORT% --model-id ninfer-35b ^
  --max-context %CTX% ^
  --prefill-chunk %PREFILL% ^
  --api-key "%API_KEY%" ^
  --expert-residency host --expert-cache-mib %CACHE% ^
  --host-kv-mib %HOSTKV% ^
  --kv-resident all --kv-dtype rk8v4 ^
  --ngram-table "%NGRAM%" ^
  --temperature 0.9 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec mtp --draft-tokens 3 ^
  --vision --vision-residency overlay --vision-max-merged 16384 > "%~dp0serve-35b-mtp.log" 2>&1

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
