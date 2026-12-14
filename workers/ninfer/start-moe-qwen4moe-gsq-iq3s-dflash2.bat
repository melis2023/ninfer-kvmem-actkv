@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B GSQ IQ3_S DFlash2 (128K, q4, rk8v4, kv32768, cache 12000)

REM Tuned on RTX 5060 Ti 16 GB + 32 GB system RAM, 2026-12-10.
REM 128K: kv-resident 32768 (Strata's default) keeps the window in VRAM and
REM streams the rest from host KV; the freed VRAM goes to the expert cache.
REM Measured: cache 10500 -> decode 79.0 at 127K, free about 935 MiB.
set "BIN=%~dp0"
set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"
if not exist "%EXE%" set "EXE=%BIN%ninfer-serve.exe"

REM GSQ-RCO IQ3_S model WITH the dflash2 component (required by --spec dflash2).
set "MODEL=I:\model\gsq\ninfer-newmtp\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.ninfer"

REM q4 IQ4_NL table; rows are read from the file on demand.
set "NGRAM=I:\model\q4km\q4-ngram.ninfer"

set "CTX=256000"
set "KV=int8"
set "CACHE=7000"
set "HOSTKV=4096"
set "KVRES=auto"
set "PREFILL=1024"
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

echo.
echo Qwen4-35B-A3B GSQ IQ3_S DFlash2  ctx=%CTX%  kv=%KV%  kvres=%KVRES%  cache=%CACHE%  table=q4
echo Server output follows; the request lines show prefill/decode/accept live.
echo.

"%EXE%" ^
  "%MODEL%" ^
  --host 127.0.0.1 --port %PORT% --model-id ninfer-35b --api-key "%API_KEY%" ^
  --max-context %CTX% ^
  --prefill-chunk %PREFILL% ^
  --expert-residency host --expert-cache-mib auto ^
  --host-kv-mib %HOSTKV% ^
  --kv-resident %KVRES% --kv-dtype %KV% ^
  --ngram-table "%NGRAM%" ^
  --ngram-residency disk ^
  --temperature 0.9 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.3 ^
  --spec dflash2 --draft-tokens 4 ^
  --vision --vision-residency overlay --vision-max-merged 16384 ^
  --cors

REM Vision stays in host RAM and borrows device memory per image.
REM Qwen4 DFlash2 ignores --ngram-draft-tokens; the table only serves PLE rows.

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
