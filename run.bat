@echo off
if not exist "%~dp0frontend\dist\index.html" (
    echo Production frontend build not found. Building now...
    call "%~dp0build.bat"
    if errorlevel 1 exit /b 1
)
echo Launching LoRA Dataset Studio at http://127.0.0.1:8000
start "" http://127.0.0.1:8000
uv run --project "%~dp0backend" uvicorn main:app --app-dir "%~dp0backend" --host 127.0.0.1 --port 8000
