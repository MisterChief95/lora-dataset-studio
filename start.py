"""Launch FastAPI backend and Vite frontend dev server concurrently."""
from __future__ import annotations

import shutil
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"


def main() -> int:
    uv = shutil.which("uv") or "uv"
    pnpm = shutil.which("pnpm") or "pnpm"

    backend_cmd = [
        uv,
        "run",
        "--project",
        str(BACKEND),
        "python",
        "-m",
        "uvicorn",
        "main:app",
        "--app-dir",
        str(BACKEND),
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--reload",
    ]
    frontend_cmd = [pnpm, "--dir", str(FRONTEND), "dev"]

    print("Starting FastAPI backend on http://127.0.0.1:8000")
    print("Starting Vite frontend on  http://localhost:5173")
    print("Press Ctrl+C to stop both servers.\n")

    procs = [
        subprocess.Popen(backend_cmd, cwd=ROOT),
        subprocess.Popen(frontend_cmd, cwd=ROOT),
    ]

    def shutdown(*_args) -> None:
        for p in procs:
            if p.poll() is None:
                p.terminate()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while all(p.poll() is None for p in procs):
            for p in procs:
                try:
                    p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        shutdown()
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()

    return 0


if __name__ == "__main__":
    sys.exit(main())
