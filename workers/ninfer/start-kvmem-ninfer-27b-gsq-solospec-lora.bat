@echo off
setlocal EnableExtensions

title KVMem server (ninfer backend) - Qwen3.8-27B GSQ-RCO IQ3_S + SoloSpec LoRA

REM launcher directory
set "BIN=%~dp0"
set "EXE=%BIN%ninfer-serve.exe"

REM model (SoloSpec runs on the frozen target; no drafter component is needed)
set "MODEL=I:\model\ninfer\Qwen3.8-27B-GSQ-RCO-IQ3_S-q4km-mtp-dflash2.ninfer"
if not exist "%MODEL%" set "MODEL=I:\model\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.ninfer"

REM SoloSpec two-pass LoRA draft adapter and LiteTree runtime files
set "ADAPTER=I:\model\loras\solospec"

if not exist "%EXE%" (
    echo ERROR: worker missing: "%EXE%"
    pause
    exit /b 2
)
if not exist "%MODEL%" (
    echo ERROR: model missing: "%MODEL%"
    pause
    exit /b 2
)
if not exist "%ADAPTER%\adapter.lora" (
    echo ERROR: SoloSpec adapter missing: "%ADAPTER%\adapter.lora"
    pause
    exit /b 2
)
if not exist "%ADAPTER%\litetree\head.bin" (
    echo ERROR: LiteTree head missing: "%ADAPTER%\litetree\head.bin"
    pause
    exit /b 2
)
if not exist "%ADAPTER%\litetree\tables.bin" (
    echo ERROR: LiteTree tables missing: "%ADAPTER%\litetree\tables.bin"
    pause
    exit /b 2
)

cd /d "%BIN%"

"%EXE%" ^
  "%MODEL%" ^
  --model-id ninfer-27b ^
  --port 18200 --host 127.0.0.1 ^
  --max-context 262144 ^
  --prefill-chunk 256 ^
  --kvmem-budget 36834 --kvmem-gen-reserve 2048 --kvmem-host-mib 12288 ^
  --kvmem-keep ^
  --device-state-slots 0 ^
  --ngram-draft-tokens 0 ^
  --kv-dtype rk8v4 ^
  --spec solospec --draft-tokens 31 --solospec-adapter "%ADAPTER%" ^
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --vision --vision-residency cpu --vision-max-merged 256 ^
  --default-reasoning-effort xhigh

set "RC=%ERRORLEVEL%"
echo.
echo Server exited with code %RC%.
pause
endlocal & exit /b %RC%
