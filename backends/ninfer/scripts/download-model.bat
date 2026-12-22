@echo off
setlocal enabledelayedexpansion

rem Downloads one pinned artifact and the artifacts it needs, verifies each, and only then promotes
rem it to its final name.
rem
rem   download-model.bat <key>     the artifact and what it needs (a model's n-gram table, an
rem                                adapter's base model)
rem   download-model.bat --list    every key
rem
rem The file model-catalog.txt lists the repositories, revisions, sizes, digests and dependencies.
rem See https://iamwavecut.github.io/ninfer-all/docs/models.html
rem The qwen38-27b file includes MTP and DFlash2. It also supplies the reference 27B weights
rem for the calculator at https://iamwavecut.github.io/ninfer-all/docs/config-calculator.html
rem Tests that require qwen36-27b need that exact artifact.
rem
rem Run with no argument (for instance by double-clicking it) it lists the keys and asks for one; an
rem unknown key prints the usage and exits 2.
rem
rem Environment: NINFER_MODEL_DIR (default: models\ at the repo root in a checkout, or beside this
rem file in the release archive), NINFER_SKIP_SHA256=1 to accept a file on size alone.
rem
rem Uses aria2c (16 parallel ranges) when it is on PATH, since single-stream curl against these
rem artifacts has been observed to throttle to ~1 MB/s or stall outright; falls back to curl
rem otherwise. Install it with `winget install aria2.aria2` or `choco install aria2` to opt in.

set "ROOT=%~dp0"
set "CATALOG=%ROOT%model-catalog.txt"
if not exist "%CATALOG%" (
  echo Missing "!CATALOG!"
  exit /b 1
)
if "%~1"=="" goto :menu
if /i "%~1"=="-h" goto :usage_help
if /i "%~1"=="--help" goto :usage_help
if /i "%~1"=="--list" goto :list_only
set "KEY=%~1"
goto :start

:menu
echo Which model do you want to download? Type its key; what it needs comes with it.
echo.
call :list
echo.
set "KEY="
rem set /p leaves KEY empty when it cannot read a line (no console, closed stdin). Refuse rather
rem than pick a model nobody chose.
set /p "KEY=Key: "
if not defined KEY exit /b 2
goto :start

:list_only
call :list
exit /b 0

:usage_help
call :usage
exit /b 0

:usage
echo usage: %~nx0 ^<key^> ^| --list
echo.
call :list
exit /b 0

rem One line a key: the key, its kind and its title.
:list
for /f "usebackq eol=# tokens=1,2,10 delims=|" %%a in ("%CATALOG%") do (
  set "LIST_KEY=%%a                                    "
  set "LIST_KIND=%%b        "
  echo   !LIST_KEY:~0,36! !LIST_KIND:~0,8! %%c
)
exit /b 0

:start
call :lookup "%KEY%"
if not defined E_KIND (
  echo Unknown key: !KEY!
  echo.
  call :usage
  exit /b 2
)

rem Two layouts share this script. In the release archive it sits at the archive root beside
rem models\. In a checkout it sits in scripts\, one level under the repo root, and models\ (see
rem .gitignore) is beside the repo root, not beside this script -- a directory named scripts with a
rem CMakeLists.txt above it tells the two apart (a bare CMakeLists.txt probe would misfire on an
rem archive unpacked beneath any source tree), matching run.bat's own default so a model
rem downloaded here is found there.
for %%I in ("%ROOT%..") do set "REPO_ROOT=%%~fI"
for %%I in ("%ROOT%.") do set "SCRIPT_DIRNAME=%%~nxI"
set "MODEL_DIR=%ROOT%models"
if /i "%SCRIPT_DIRNAME%"=="scripts" if exist "%REPO_ROOT%\CMakeLists.txt" set "MODEL_DIR=%REPO_ROOT%\models"
if defined NINFER_MODEL_DIR set "MODEL_DIR=%NINFER_MODEL_DIR%"

rem The key first, then what it needs, each once: an adapter needs its base model, which needs its
rem table.
set "ORDER= "
call :add "%KEY%" "%KEY%"
if errorlevel 1 exit /b 1
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
for %%K in (!ORDER!) do (
  call :fetch "%%K"
  if errorlevel 1 exit /b 1
)
exit /b 0

rem Sets E_KIND, E_REPO, E_REV, E_FILE, E_BYTES, E_SHA, E_NEEDS and E_TITLE from the catalog line
rem of key %1, or leaves E_KIND undefined.
:lookup
set "E_KIND="
for /f "usebackq eol=# tokens=1-10 delims=|" %%a in ("%CATALOG%") do (
  if /i "%%a"=="%~1" (
    set "E_KIND=%%b"
    set "E_REPO=%%c"
    set "E_REV=%%d"
    set "E_FILE=%%e"
    set "E_BYTES=%%f"
    set "E_SHA=%%g"
    set "E_NEEDS=%%h"
    set "E_TITLE=%%j"
  )
)
exit /b 0

rem Appends key %1 and, after it, what it needs to ORDER, skipping keys already there. %2 is the key
rem that needs it, for the error message.
:add
if not "!ORDER: %~1 =!"=="!ORDER!" exit /b 0
call :lookup "%~1"
if not defined E_KIND (
  echo model-catalog.txt: %~2 needs %~1, which it does not list
  exit /b 1
)
set "ORDER=!ORDER!%~1 "
if "!E_NEEDS!"=="-" exit /b 0
rem Expand before FOR splits its list. A delayed substitution would split at the comma.
for %%N in (%E_NEEDS:,= %) do (
  call :add "%%N" "%~1"
  if errorlevel 1 exit /b 1
)
exit /b 0

:fetch
call :lookup "%~1"
set "REVISION=!E_REV!"
set "EXPECTED_SIZE=!E_BYTES!"
set "EXPECTED_SHA256=!E_SHA!"
set "MODEL=!MODEL_DIR!\!E_FILE!"
rem Staged under a digest-scoped name so that curl -C - can only ever resume the same artifact.
rem curl -C - resumes by appending at the current file length, without checking what wrote those
rem bytes, so a leftover partial of another file under the same name -- for instance the one an older
rem catalog listed, on any machine that ran an older script -- would be spliced onto the head of this
rem one: a file of entirely plausible size that is corrupt throughout. A name that carries the
rem catalog's sha256 means a resume can only ever continue the same artifact, and the checks below
rem are what promote it to the final name.
set "PART=!MODEL!.!EXPECTED_SHA256:~0,16!.part"
set "PART_NAME=!E_FILE!.!EXPECTED_SHA256:~0,16!.part"

if exist "!MODEL!" (
  call :verify "!MODEL!"
  if "!VERIFY_OK!"=="1" (
    echo Model already present: !MODEL!
    exit /b 0
  )
  echo Existing !MODEL! does not match the catalog's size and sha256; fetching the listed file.
  echo If it is the v2 file from an earlier release, you can upgrade it instead of downloading:
  echo   python tools\upgrade_ninfer_v2_to_v3.py "!MODEL!" "!MODEL!.v3" ^&^& move /y "!MODEL!.v3" "!MODEL!"
)

echo Downloading !E_TITLE!...
set "URL=https://huggingface.co/!E_REPO!/resolve/!REVISION!/!E_FILE!"
where /q aria2c
if not errorlevel 1 (
  rem 16 parallel ranges over one file, not single-stream curl. On the Vast rental boxes this repo
  rem downloads at ~98 MB/s over aria2c against the same throttled-to-~1MB/s (and once outright
  rem stalled at 11 of 21 GiB) single-stream curl -- see https://iamwavecut.github.io/ninfer-all/scripts/multi-gpu-testing/. -c
  rem resumes into the same .part name curl would use, and HuggingFace serves ranges fine.
  aria2c -x16 -s16 -c --file-allocation=none -d "!MODEL_DIR!" -o "!PART_NAME!" "!URL!"
) else (
  curl.exe -L -C - --fail --output "!PART!" "!URL!"
)
if errorlevel 1 (
  echo Download failed. Run this file again to resume.
  exit /b 1
)

call :verify "!PART!"
if not "!VERIFY_OK!"=="1" (
  echo Downloaded file at "!PART!" does not match the catalog ^(!EXPECTED_SIZE! bytes, sha256 !EXPECTED_SHA256!^).
  echo Delete it and run this file again. If it fails again, !E_REPO! has published
  echo a newer file: download the latest NInfer-all release, whose catalog lists it.
  exit /b 1
)

move /y "!PART!" "!MODEL!" >nul
if errorlevel 1 (
  echo Failed to move "!PART!" to "!MODEL!". Delete "!PART!" and run this file again.
  exit /b 1
)
echo Model ready: !MODEL!
set "TESTS_VARIABLE="
if /i "%~1"=="qwen38-27b" set "TESTS_VARIABLE=NINFER_QWEN3_8_27B_WEIGHTS"
if /i "%~1"=="qwen36-27b" set "TESTS_VARIABLE=NINFER_QWEN3_6_27B_WEIGHTS"
if /i "%~1"=="qwen36-35b-a3b" set "TESTS_VARIABLE=NINFER_QWEN3_6_35B_A3B_WEIGHTS"
if defined TESTS_VARIABLE echo Point the tests at it with:  set !TESTS_VARIABLE!=!MODEL!
exit /b 0

rem Verifies %1 against EXPECTED_SIZE and, unless NINFER_SKIP_SHA256=1, EXPECTED_SHA256, setting
rem VERIFY_OK to 1 or 0. Used both for an existing MODEL (so a same-sized-but-corrupt file is not
rem accepted forever just because it happened to pass once, or was replaced out from under this
rem script) and for a freshly downloaded PART -- one check that cannot drift out of sync with
rem itself. ACTUAL_SHA256 is cleared before the for /f loop below: setlocal inherits existing
rem environment variables, so a stale ACTUAL_SHA256 left over from outside this script would
rem otherwise survive "if not defined" and be compared unchanged.
:verify
set "VERIFY_OK=0"
set "VERIFY_PATH=%~1"
for %%A in ("%VERIFY_PATH%") do set "VERIFY_SIZE=%%~zA"
if not "!VERIFY_SIZE!"=="%EXPECTED_SIZE%" exit /b 0
if "%NINFER_SKIP_SHA256%"=="1" (
  set "VERIFY_OK=1"
  exit /b 0
)
set "ACTUAL_SHA256="
for /f "skip=1 delims=" %%H in ('certutil -hashfile "%VERIFY_PATH%" SHA256') do (
  if not defined ACTUAL_SHA256 set "ACTUAL_SHA256=%%H"
)
set "ACTUAL_SHA256=!ACTUAL_SHA256: =!"
if /i "!ACTUAL_SHA256!"=="%EXPECTED_SHA256%" set "VERIFY_OK=1"
exit /b 0
