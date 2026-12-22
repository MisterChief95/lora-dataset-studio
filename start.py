"""Launch FastAPI backend and Vite frontend dev server concurrently.

Pass --accept-lan to use the app from other devices on your network.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LoRA Dataset Studio in development mode.")
    parser.add_argument(
        "--accept-lan",
        action="store_true",
        help="allow other devices on your network to use the app (no password: trusted networks only)",
    )
    args = parser.parse_args()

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
    if args.accept_lan:
        # Only Vite listens on the network; it proxies API calls to the backend on this machine
        os.environ["LORA_STUDIO_ACCEPT_LAN"] = "1"
        frontend_cmd += ["--host", "0.0.0.0"]
        print("LAN access is ON with no password: anyone on this network can open any folder on this PC. Other devices: http://<this PC's IP address>:5173")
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
