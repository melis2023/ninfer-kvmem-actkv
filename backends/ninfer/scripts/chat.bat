@echo off
setlocal
rem ---------------------------------------------------------------------------------------------
rem Serve a model and open its chat in the browser once the server answers.
rem
rem   chat.bat [model] [profile] [-- server options]      the arguments of run.bat
rem
rem The page is the WebUI built into ninfer-serve (https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui, WebUI). Closing this window stops
rem the server. NINFER_HOST and NINFER_PORT move the server as they do for run.bat; a --host or
rem --port among the server options moves it too, but this script does not read them and would open
rem the page at the old address. NINFER_BROWSER names a program to open the page with instead of the
rem default browser.
rem ---------------------------------------------------------------------------------------------
set "CHAT_HOST=127.0.0.1"
if not "%NINFER_HOST%"=="" if not "%NINFER_HOST%"=="0.0.0.0" set "CHAT_HOST=%NINFER_HOST%"
set "CHAT_PORT=8080"
if not "%NINFER_PORT%"=="" set "CHAT_PORT=%NINFER_PORT%"
set "CHAT_URL=http://%CHAT_HOST%:%CHAT_PORT%"
rem The waiter shares this console, so closing the window ends it with the server, and it stops when
rem its flag file goes, which is when run.bat returns. /health answers once the model is loaded; the
rem first start on a card without a built-in profile calibrates it first, hence the half hour.
set "CHAT_FLAG=%TEMP%\ninfer-chat-%RANDOM%%RANDOM%.wait"
type nul > "%CHAT_FLAG%"
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 1800 -and (Test-Path -LiteralPath $env:CHAT_FLAG); $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 ($env:CHAT_URL + '/health'); if ($r.StatusCode -eq 200) { if ($env:NINFER_BROWSER) { Start-Process $env:NINFER_BROWSER -ArgumentList ($env:CHAT_URL + '/') } else { Start-Process ($env:CHAT_URL + '/') }; exit } } catch { }; Start-Sleep -Seconds 1 }"
call "%~dp0run.bat" %*
set "CHAT_STATUS=%ERRORLEVEL%"
del "%CHAT_FLAG%" >nul 2>&1
rem Started from a shortcut the window would close over the server's message.
if not "%CHAT_STATUS%"=="0" pause
endlocal & exit /b %CHAT_STATUS%
