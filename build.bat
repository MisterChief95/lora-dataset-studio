@echo off
echo Building production frontend bundle...
pnpm --dir "%~dp0frontend" build
if errorlevel 1 exit /b 1
echo.
echo Build complete! Run run.bat to launch LoRA Dataset Studio on http://127.0.0.1:8000
