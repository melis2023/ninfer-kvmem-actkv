@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B GSQ IQ3_S DFlash2 (128K, spec dflash2)

REM Tested with this source build (c13957a2); fall back to the worker's own exe.
set "BIN=%~dp0"
set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"
if not exist "%EXE%" set "EXE=%BIN%ninfer-serve.exe"

REM GSQ-RCO IQ3_S model, 17.21 GiB, with Vision/MTP/DFlash2.
set "MODEL=I:\model\apex\qwen4moe-gsq-iq3s.ninfer"

REM The Q4_K_M n-gram table is shared: its PLE rows match this model.
set "NGRAM=I:\model\apex\qwen4moe-ud-q4km-ngram.ninfer"

REM 128K target speed: 85.0 tok/s decode, 73.1 s for 127K prompt + 800 tokens.
REM 7600 allocates 6993 MiB, leaves about 1.0 GiB free.
REM "auto" allocates 7862 MiB and decodes 87.5 tok/s, but leaves only ~80 MiB:
REM use it only on a GPU dedicated to this server.
set "CTX=131072"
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
  --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec dflash2 --draft-tokens 4 --draft-min-p 0.7 ^
  --ngram-draft-tokens 15

REM For images add:
REM   --vision --vision-residency overlay --vision-max-merged 16384

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
