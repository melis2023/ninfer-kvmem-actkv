@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B GSQ IQ3_S DFlash2 (128K, spec dflash2)

REM Tested with this source build (c13957a2); fall back to the worker's own exe.
set "BIN=%~dp0"
set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"
if not exist "%EXE%" set "EXE=%BIN%ninfer-serve.exe"

REM GSQ-RCO IQ3_S model WITH the dflash2 component (required by --spec dflash2).
set "MODEL=I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.ninfer"

REM N-gram table whose PLE rows match this model.
set "NGRAM=I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002-ngram.ninfer"

REM 128K target speed: 85.0 tok/s decode, 73.1 s for 127K prompt + 800 tokens.
REM 7600 allocates 6993 MiB, leaves about 1.0 GiB free.
REM "auto" allocates 7862 MiB and decodes 87.5 tok/s, but leaves only ~80 MiB:
REM use it only on a GPU dedicated to this server.
set "CTX=256000"
set "CACHE=7600"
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
  --kv-resident all --kv-dtype rk8v4 ^
  --ngram-table "%NGRAM%" ^
  --temperature 0.9 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --post-thinking --post-thinking-temperature 0.6 ^
  --spec dflash2 --draft-tokens 4 --draft-min-p 0.7 ^
  --ngram-draft-tokens 15 ^
  --vision --vision-residency overlay --vision-max-merged 16384 ^
  --cors

REM Vision is enabled above: tower stays in host RAM and borrows device memory per image.
REM Switch to --vision-residency cpu if VRAM is tight (caps --vision-max-merged at 256).

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
