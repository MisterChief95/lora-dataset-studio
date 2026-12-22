@echo off
setlocal EnableDelayedExpansion

set "ROOT=%~dp0"
set "DIST=%ROOT%frontend\dist"
set "STAMP=%DIST%\.build_commit"
set "NEED_BUILD=0"
set "BUILD_ONLY=0"

set "HOST=127.0.0.1"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--build" (
    set "NEED_BUILD=1"
) else if /I "%~1"=="-b" (
    set "NEED_BUILD=1"
) else if /I "%~1"=="--build-only" (
    set "NEED_BUILD=1"
    set "BUILD_ONLY=1"
) else if /I "%~1"=="--accept-lan" (
    set "HOST=0.0.0.0"
    set "LORA_STUDIO_ACCEPT_LAN=1"
) else (
    echo Unknown option: %~1 ^(expected --build, --build-only or --accept-lan^)
    exit /b 2
)
shift
goto parse_args
:args_done

if not exist "%DIST%\index.html" set "NEED_BUILD=1"

set "CUR_REV="
set "DIRTY="
for /f "delims=" %%i in ('git -C "%ROOT%." rev-parse HEAD 2^>nul') do set "CUR_REV=%%i"
for /f "delims=" %%i in ('git -C "%ROOT%." status --porcelain -- frontend 2^>nul') do set "DIRTY=1"

if "%NEED_BUILD%"=="0" if defined CUR_REV (
    set "BUILT_REV="
    if exist "%STAMP%" set /p BUILT_REV=<"%STAMP%"
    if /I not "!BUILT_REV!"=="!CUR_REV!" set "NEED_BUILD=1"
    if defined DIRTY set "NEED_BUILD=1"
)

if "%NEED_BUILD%"=="1" (
    echo Building production frontend bundle...
    call pnpm --dir "%ROOT%frontend" build
    if errorlevel 1 exit /b 1
    if defined CUR_REV if not defined DIRTY (
        > "%STAMP%" echo !CUR_REV!
    )
    echo Build complete!
    echo.
)

if "%BUILD_ONLY%"=="1" exit /b 0

echo Launching LoRA Dataset Studio at http://127.0.0.1:8000
if "%HOST%"=="0.0.0.0" echo LAN access is ON with no password: anyone on this network can open any folder on this PC. Other devices: http://^<this PC's IP address^>:8000
start "" http://127.0.0.1:8000
uv run --project "%ROOT%backend" python -m uvicorn main:app --app-dir "%ROOT%backend" --host %HOST% --port 8000
