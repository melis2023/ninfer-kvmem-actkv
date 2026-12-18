@echo off
setlocal EnableExtensions

title Qwen4-35B-A3B GSQ IQ3_S DFlash2 (int8 KV, kv-resident auto)

REM Tuned on RTX 5060 Ti 16 GB + 32 GB system RAM.
REM This launcher streams QSA KV from pinned host memory (--kv-resident auto):
REM the window that fits the device stays there and the rest is read per query.
set "BIN=%~dp0"
set "EXE=%BIN%ninfer-serve.exe"
if not exist "%EXE%" set "EXE=I:\llama\infer-kvmem-rebase-build\apps\ninfer-serve.exe"

REM GSQ-RCO IQ3_S model WITH the dflash2 component (required by --spec dflash2).
set "MODEL=I:\model\gsq\Qwen4-35B-A3B-GSQ-RCO-IQ3_S.ninfer"

REM q4 IQ4_NL table; rows are read from the file on demand.
set "NGRAM=I:\model\q4km\q4-ngram.ninfer"

set "CTX=256000"
set "KV=rk8v4"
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
echo Qwen4-35B-A3B GSQ IQ3_S DFlash2  ctx=%CTX%  kv=%KV%  kvres=%KVRES%  table=q4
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
  --ngram-residency ram-hot  ^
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
