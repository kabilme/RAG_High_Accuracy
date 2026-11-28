"""Hardware-aware environment setup script for Windows, Linux, and macOS."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], cwd: Path | None = None, extra_env: dict[str, str] | None = None) -> int:
    print(">>", " ".join(cmd))
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, cwd=str(cwd or PROJECT_ROOT), env=env).returncode


def detect_gpu_vendor_hint() -> str:
    """Detect NVIDIA/AMD/Intel/Apple before installing hardware-specific PyTorch/llama wheels."""
    sys_name = platform.system()
    if sys_name == "Darwin" and platform.machine().lower() == "arm64":
        return "apple_metal"

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=4)
            if "GPU" in out:
                return "nvidia_cuda"
        except Exception:
            pass

    if shutil.which("vulkaninfo"):
        try:
            res = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=5)
            if "GPU0" in (res.stdout or ""):
                return "vulkan"
        except Exception:
            pass
    return "cpu"


def main() -> int:
    venv_dir = PROJECT_ROOT / ".venv"
    py_exe = (
        venv_dir / "Scripts" / "python.exe"
        if platform.system() == "Windows"
        else venv_dir / "bin" / "python"
    )

    if not py_exe.exists():
        print(f"Creating virtual environment in {venv_dir}...")
        if run([sys.executable, "-m", "venv", str(venv_dir)]) != 0:
            return 1

    run([str(py_exe), "-m", "pip", "install", "--upgrade", "pip"])

    hw_kind = detect_gpu_vendor_hint()
    print(f"Detected setup hardware profile: {hw_kind}")

    # Install PyTorch matching actual GPU capability (never install CUDA on non-NVIDIA systems)
    if hw_kind == "nvidia_cuda":
        rc = run([str(py_exe), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu124"])
        if rc != 0:
            run([str(py_exe), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    elif hw_kind == "apple_metal":
        run([str(py_exe), "-m", "pip", "install", "torch"])
    else:
        run([str(py_exe), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])

    # Install llama-cpp-python & ONNX Runtime matching platform and detected GPU backend
    if platform.system() == "Windows":
        if hw_kind == "nvidia_cuda":
            rc = run([
                str(py_exe), "-m", "pip", "install", "llama-cpp-python",
                "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124",
            ])
        elif hw_kind == "vulkan":
            rc = run([
                str(py_exe), "-m", "pip", "install",
                "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38-vulkan/llama_cpp_python-0.3.38-py3-none-win_amd64.whl",
            ])
        else:
            rc = 1

        if rc != 0:
            print("Falling back to CPU llama-cpp-python installation...")
            run([
                str(py_exe), "-m", "pip", "install",
                "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl",
            ])

        # Windows ONNX Runtime (DirectML on supported GPU systems, CPU onnxruntime otherwise)
        if hw_kind in {"vulkan", "nvidia_cuda"}:
            if run([str(py_exe), "-m", "pip", "install", "onnxruntime-directml"]) != 0:
                run([str(py_exe), "-m", "pip", "install", "onnxruntime"])
        else:
            run([str(py_exe), "-m", "pip", "install", "onnxruntime"])
    else:
        # Linux & macOS
        if hw_kind == "nvidia_cuda":
            rc = run(
                [str(py_exe), "-m", "pip", "install", "llama-cpp-python", "--no-cache-dir"],
                extra_env={"CMAKE_ARGS": "-DGGML_CUDA=on"},
            )
        elif hw_kind == "vulkan":
            rc = run(
                [str(py_exe), "-m", "pip", "install", "llama-cpp-python", "--no-cache-dir"],
                extra_env={"CMAKE_ARGS": "-DGGML_VULKAN=on"},
            )
        elif hw_kind == "apple_metal":
            rc = run(
                [str(py_exe), "-m", "pip", "install", "llama-cpp-python", "--no-cache-dir"],
                extra_env={"CMAKE_ARGS": "-DGGML_METAL=on"},
            )
        else:
            rc = 1

        if rc != 0:
            print("Installing CPU llama-cpp-python...")
            run([str(py_exe), "-m", "pip", "install", "llama-cpp-python"])

    # Install core backend requirements (includes onnxruntime on Linux & macOS)
    req_file = PROJECT_ROOT / "backend" / "requirements.txt"
    if run([str(py_exe), "-m", "pip", "install", "-r", str(req_file)]) != 0:
        return 1

    # Verify onnxruntime is importable on every platform for RapidOCR / ONNX backends
    if run([str(py_exe), "-c", "import onnxruntime"]) != 0:
        run([str(py_exe), "-m", "pip", "install", "onnxruntime"])

    # Initialize local directories, SQLite schema, and save hardware profile
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    subprocess.run(
        [
            str(py_exe), "-c",
            "from backend.app.container import AppContainer; c = AppContainer(); c.startup(load_models=False); c.shutdown(); print('Database and hardware profile initialized.')",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=True,
    )

    # Install frontend dependencies if npm is available
    npm = shutil.which("npm")
    frontend_dir = PROJECT_ROOT / "frontend"
    if npm and (frontend_dir / "package.json").exists():
        run([npm, "install"], cwd=frontend_dir)

    print("Setup completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
