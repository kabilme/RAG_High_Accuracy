"""Cross-platform launcher starting FastAPI backend and Vite frontend locally."""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    venv_py = (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        if platform.system() == "Windows"
        else PROJECT_ROOT / ".venv" / "bin" / "python"
    )
    py = str(venv_py) if venv_py.exists() else sys.executable

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    backend_cmd = [
        py, "-m", "uvicorn", "backend.app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000",
    ]
    print("Starting FastAPI backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(backend_cmd, cwd=str(PROJECT_ROOT), env=env)

    frontend_proc = None
    npm = shutil.which("npm")
    frontend_dir = PROJECT_ROOT / "frontend"
    if npm and (frontend_dir / "node_modules").exists():
        print("Starting Vite React frontend on http://127.0.0.1:5173 ...")
        frontend_proc = subprocess.Popen(
            [npm, "run", "dev"],
            cwd=str(frontend_dir),
            shell=(platform.system() == "Windows"),
        )

    def shutdown(*_args):
        for proc in (frontend_proc, backend_proc):
            if proc and proc.poll() is None:
                proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        if backend_proc.poll() is not None:
            if frontend_proc and frontend_proc.poll() is None:
                frontend_proc.terminate()
            return backend_proc.returncode or 0
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())

