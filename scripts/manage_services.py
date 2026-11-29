"""Cross-platform background launcher and stopper for Local RAG backend and frontend."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
BACKEND_PID_FILE = LOGS_DIR / "backend.pid"
FRONTEND_PID_FILE = LOGS_DIR / "frontend.pid"


def _ancestor_pids() -> set[int]:
    pids: set[int] = {os.getpid()}
    try:
        cur = psutil.Process(os.getpid())
        for parent in cur.parents():
            pids.add(parent.pid)
    except Exception:
        pass
    return pids


def _terminate_pid_tree(pid: int, protected_pids: set[int]) -> None:
    if pid in protected_pids:
        return
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    targets = [p for p in proc.children(recursive=True) + [proc] if p.pid not in protected_pids]
    for p in targets:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(targets, timeout=4)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def _open_log_file(path: Path):
    try:
        return path.open("wb")
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{int(time.time())}{path.suffix}")
        return alt.open("wb")


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop_services() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    protected = _ancestor_pids()
    stopped_any = False

    for pid_file in (BACKEND_PID_FILE, FRONTEND_PID_FILE):
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.isdigit():
                _terminate_pid_tree(int(raw), protected)
                stopped_any = True
            try:
                pid_file.unlink()
            except OSError:
                pass

    root_norm = str(PROJECT_ROOT).lower()
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = proc.info["pid"]
            if pid in protected:
                continue
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if not cmd:
                continue
            if "backend.app.main:app" in cmd or (
                "vite" in cmd and (root_norm in cmd or "rag_high_accuracy" in cmd)
            ):
                _terminate_pid_tree(pid, protected)
                stopped_any = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    print(
        "Local RAG backend and frontend processes stopped."
        if stopped_any
        else "No running Local RAG services found."
    )
    return 0


def start_services(backend_port: int = 8000, frontend_port: int = 5173) -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stop_services()

    py_exe = (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        if platform.system() == "Windows"
        else PROJECT_ROOT / ".venv" / "bin" / "python"
    )
    if not py_exe.exists():
        py_exe = Path(sys.executable)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PYTHONUTF8"] = "1"

    creation_flags = 0
    startup_info = None
    if platform.system() == "Windows":
        creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        startup_info = subprocess.STARTUPINFO()
        startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup_info.wShowWindow = subprocess.SW_HIDE

    backend_out_path = LOGS_DIR / "backend_stdout.log"
    backend_err_path = LOGS_DIR / "backend_stderr.log"
    backend_out = _open_log_file(backend_out_path)
    backend_err = _open_log_file(backend_err_path)

    backend_cmd = [
        str(py_exe),
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(backend_port),
        "--no-use-colors",
    ]
    print(f"Starting FastAPI backend on http://127.0.0.1:{backend_port} ...")
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=backend_out,
        stderr=backend_err,
        creationflags=creation_flags,
        startupinfo=startup_info,
        close_fds=True,
    )
    BACKEND_PID_FILE.write_text(str(backend_proc.pid), encoding="utf-8")

    frontend_dir = PROJECT_ROOT / "frontend"
    vite_js = frontend_dir / "node_modules" / "vite" / "bin" / "vite.js"
    node_exe = shutil.which("node")
    npm_exe = shutil.which("npm.cmd" if platform.system() == "Windows" else "npm")

    if (frontend_dir / "node_modules").exists() and ((vite_js.exists() and node_exe) or npm_exe):
        print(f"Starting Vite React frontend on http://127.0.0.1:{frontend_port} ...")
        fe_out = _open_log_file(LOGS_DIR / "frontend_stdout.log")
        fe_err = _open_log_file(LOGS_DIR / "frontend_stderr.log")
        if vite_js.exists() and node_exe:
            fe_cmd = [node_exe, str(vite_js), "--host", "127.0.0.1", "--port", str(frontend_port)]
        else:
            fe_cmd = [npm_exe, "run", "dev"]
        frontend_proc = subprocess.Popen(
            fe_cmd,
            cwd=str(frontend_dir),
            stdin=subprocess.DEVNULL,
            stdout=fe_out,
            stderr=fe_err,
            creationflags=creation_flags,
            startupinfo=startup_info,
            close_fds=True,
        )
        FRONTEND_PID_FILE.write_text(str(frontend_proc.pid), encoding="utf-8")
    else:
        print(f"Note: frontend/node_modules not found. Serving API and built UI at http://127.0.0.1:{backend_port}")

    print("Waiting for backend startup and local model initialization...")
    deadline = time.time() + 60.0
    health_url = f"http://127.0.0.1:{backend_port}/api/health"
    with httpx.Client(trust_env=False, timeout=2.5) as client:
        while time.time() < deadline:
            if backend_proc.poll() is not None:
                err_file = Path(backend_err.name)
                err_tail = err_file.read_text(encoding="utf-8", errors="ignore")[-1200:] if err_file.exists() else ""
                print(
                    f"ERROR: Backend exited with code {backend_proc.returncode}.\n{err_tail}",
                    file=sys.stderr,
                )
                return 1
            try:
                r = client.get(health_url)
                if r.status_code == 200:
                    print(f"HTTP {r.status_code} {r.text}")
                    print("\nApplication ready:")
                    print(f"  Web UI  : http://127.0.0.1:{frontend_port}")
                    print(f"  API Docs: http://127.0.0.1:{backend_port}/docs")
                    print("Run stop.bat to shut down services.")
                    return 0
            except Exception:
                pass
            time.sleep(0.5)

    print("ERROR: Backend did not become healthy within 60 seconds. Check logs/backend_stderr.log.", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Start or stop Local High-Accuracy RAG services.")
    parser.add_argument("action", choices=["start", "stop"])
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=5173)
    args = parser.parse_args()
    return (
        start_services(args.backend_port, args.frontend_port)
        if args.action == "start"
        else stop_services()
    )


if __name__ == "__main__":
    raise SystemExit(main())
