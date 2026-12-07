@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B GSQ IQ3_S MTP (128K, spec mtp)

REM Tested with this source build; fall back to the worker's own exe.
set "BIN=%~dp0"
set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"
if not exist "%EXE%" set "EXE=%BIN%ninfer-serve.exe"

REM GSQ-RCO IQ3_S model, with Vision/MTP; MTP drafts through its own block.
set "MODEL=I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.ninfer"

REM The Q4_K_M n-gram table is shared: its PLE rows match this model.
set "NGRAM=I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002-ngram.ninfer"

REM DFlash2's drafter no longer occupies the GPU, so its share goes to the
REM expert cache. 8192 is the requested ceiling; the engine keeps its free floor.
set "CTX=256000"
set "CACHE=8192"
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
  --spec mtp --draft-tokens 3 ^
  --ngram-draft-tokens 15 ^
  --vision --vision-residency overlay --vision-max-merged 16384

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
