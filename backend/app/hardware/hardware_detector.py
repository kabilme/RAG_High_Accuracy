"""Centralized cross-platform hardware and acceleration backend detection."""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil

from backend.app.database.schemas import GPUInfo, HardwareSnapshot
from backend.app.utils.helpers import utc_now_iso

logger = logging.getLogger(__name__)


class HardwareDetector:
    """Inspects OS, CPU, RAM, storage, GPUs, drivers, and verified acceleration backends."""

    def __init__(self, models_dir: str | Path, storage_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.storage_dir = Path(storage_dir)

    def detect(self) -> HardwareSnapshot:
        """Perform full hardware and runtime provider inspection without assuming CUDA."""
        os_name = platform.system()
        os_version = platform.platform()
        arch = platform.machine()
        py_ver = platform.python_version()

        cpu_model, cpu_vendor = self._detect_cpu_info(os_name)
        physical_cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        cpu_util = float(psutil.cpu_percent(interval=0.05))

        mem = psutil.virtual_memory()
        total_ram_mb = int(mem.total // (1024 * 1024))
        avail_ram_mb = int(mem.available // (1024 * 1024))
        ram_util = float(mem.percent)

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        storage_usage = shutil.disk_usage(self.storage_dir)
        model_usage = shutil.disk_usage(self.models_dir)

        installed_providers = self._detect_installed_providers()
        vulkan_devices = self._probe_vulkan_devices()
        nvidia_gpus, cuda_version = self._probe_nvidia_gpus()

        gpus: list[GPUInfo] = []
        if nvidia_gpus:
            gpus.extend(nvidia_gpus)

        # Detect non-NVIDIA or OS display adapters (Intel, AMD, Apple Silicon)
        os_gpus = self._probe_os_display_adapters(os_name, vulkan_devices, installed_providers)
        for og in os_gpus:
            # Avoid duplicating an NVIDIA GPU already enumerated by nvidia-smi
            if og.vendor == "NVIDIA" and any(g.vendor == "NVIDIA" for g in gpus):
                # Merge Vulkan/DirectML flags onto the NVIDIA entry
                for ng in gpus:
                    if ng.vendor == "NVIDIA":
                        ng.vulkan_supported = ng.vulkan_supported or og.vulkan_supported
                        ng.directml_supported = ng.directml_supported or og.directml_supported
                continue
            gpus.append(og)

        # Apple Silicon MPS check
        if os_name == "Darwin" and arch == "arm64":
            mps_ok = self._check_torch_mps()
            if not any(g.vendor == "Apple" for g in gpus):
                gpus.append(
                    GPUInfo(
                        index=len(gpus),
                        vendor="Apple",
                        name=f"Apple Silicon ({cpu_model})",
                        total_vram_mb=total_ram_mb,
                        free_vram_mb=avail_ram_mb,
                        is_integrated=True,
                        metal_supported=True,
                        preferred_backend="metal" if mps_ok else "cpu",
                        notes="Unified memory architecture.",
                    )
                )

        compatible_backends = self._compute_compatible_backends(gpus, installed_providers)
        gpu_available = any(
            g.cuda_compatible or g.vulkan_supported or g.directml_supported or g.metal_supported or g.rocm_supported
            for g in gpus
        )

        snapshot = HardwareSnapshot(
            os_name=os_name,
            os_version=os_version,
            architecture=arch,
            python_version=py_ver,
            cpu_model=cpu_model,
            cpu_vendor=cpu_vendor,
            physical_cores=physical_cores,
            logical_cores=logical_cores,
            cpu_utilization_pct=cpu_util,
            total_ram_mb=total_ram_mb,
            available_ram_mb=avail_ram_mb,
            ram_utilization_pct=ram_util,
            storage_total_gb=round(storage_usage.total / (1024**3), 2),
            storage_free_gb=round(storage_usage.free / (1024**3), 2),
            model_storage_free_gb=round(model_usage.free / (1024**3), 2),
            gpus=gpus,
            gpu_available=gpu_available,
            compatible_backends=compatible_backends,
            installed_inference_providers=installed_providers,
            cuda_version=cuda_version,
            detected_at=utc_now_iso(),
        )
        return snapshot

    def _detect_cpu_info(self, os_name: str) -> tuple[str, str]:
        cpu_name = platform.processor() or "Unknown CPU"
        vendor = "Unknown"

        if os_name == "Windows":
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as key:
                    cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
                    vendor = winreg.QueryValueEx(key, "VendorIdentifier")[0].strip()
            except OSError:
                pass
        elif os_name == "Linux":
            try:
                cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
                for line in cpuinfo.splitlines():
                    if line.lower().startswith("model name"):
                        cpu_name = line.split(":", 1)[1].strip()
                        break
            except OSError:
                pass
        elif os_name == "Darwin":
            try:
                out = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    text=True,
                    timeout=3,
                ).strip()
                if out:
                    cpu_name = out
            except Exception:
                pass

        low = cpu_name.lower()
        if "intel" in low:
            vendor = "Intel"
        elif "amd" in low or "ryzen" in low or "epyc" in low:
            vendor = "AMD"
        elif "apple" in low or platform.machine().lower() == "arm64":
            vendor = "Apple"
        return cpu_name, vendor

    def _detect_installed_providers(self) -> list[str]:
        providers: list[str] = ["cpu"]

        # Check PyTorch providers
        try:
            import torch

            providers.append(f"torch:{torch.__version__}")
            if torch.cuda.is_available():
                providers.append("torch_cuda")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                providers.append("torch_mps")
        except Exception:
            pass

        # Check ONNX Runtime providers (DirectML, CUDA, ROCm, CPU)
        try:
            import onnxruntime as ort

            for p in ort.get_available_providers():
                providers.append(f"onnx:{p}")
        except Exception:
            pass

        # Check llama-cpp-python GPU offload support
        try:
            import llama_cpp

            providers.append("llama_cpp_python")
            if hasattr(llama_cpp, "llama_supports_gpu_offload") and llama_cpp.llama_supports_gpu_offload():
                providers.append("llama_cpp_gpu_offload")
        except Exception:
            pass

        # Check if llama-server binary exists in PATH or models/runtime
        if self._find_llama_server_binary():
            providers.append("llama_server_binary")

        return providers

    def _find_llama_server_binary(self) -> str | None:
        runtime_dir = self.models_dir / "runtime"
        for candidate in [
            runtime_dir / "llama-server.exe",
            runtime_dir / "llama-server",
            runtime_dir / "llama-cpp" / "llama-server.exe",
            runtime_dir / "llama-cpp" / "llama-server",
        ]:
            if candidate.exists():
                return str(candidate)
        return shutil.which("llama-server")

    def _probe_nvidia_gpus(self) -> tuple[list[GPUInfo], str | None]:
        gpus: list[GPUInfo] = []
        cuda_version: str | None = None

        # Verify CUDA via torch first (never assume nvidia-smi implies PyTorch CUDA)
        torch_cuda_ok = False
        try:
            import torch

            if torch.cuda.is_available():
                torch_cuda_ok = True
                cuda_version = getattr(torch.version, "cuda", None)
        except Exception:
            pass

        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                out = subprocess.check_output(
                    [
                        smi,
                        "--query-gpu=index,name,driver_version,memory.total,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 5:
                        idx = int(parts[0])
                        name = parts[1]
                        drv = parts[2]
                        total_mb = int(float(parts[3]))
                        free_mb = int(float(parts[4]))
                        gpus.append(
                            GPUInfo(
                                index=idx,
                                vendor="NVIDIA",
                                name=name,
                                driver_version=drv,
                                total_vram_mb=total_mb,
                                free_vram_mb=free_mb,
                                is_integrated=False,
                                cuda_compatible=torch_cuda_ok,
                                cuda_version=cuda_version,
                                preferred_backend="cuda" if torch_cuda_ok else "vulkan",
                                notes=(
                                    "CUDA runtime verified."
                                    if torch_cuda_ok
                                    else "NVIDIA GPU present; PyTorch CUDA not installed."
                                ),
                            )
                        )
            except Exception as exc:
                logger.debug("nvidia-smi probe failed: %s", exc)

        # Fallback: torch.cuda available without nvidia-smi in PATH
        if not gpus and torch_cuda_ok:
            try:
                import torch

                for idx in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(idx)
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    gpus.append(
                        GPUInfo(
                            index=idx,
                            vendor="NVIDIA",
                            name=props.name,
                            total_vram_mb=int(total_b // (1024 * 1024)),
                            free_vram_mb=int(free_b // (1024 * 1024)),
                            is_integrated=False,
                            cuda_compatible=True,
                            cuda_version=cuda_version,
                            preferred_backend="cuda",
                            notes="Detected via PyTorch CUDA.",
                        )
                    )
            except Exception:
                pass

        return gpus, cuda_version

    def _probe_vulkan_devices(self) -> list[dict[str, Any]]:
        vulkaninfo = shutil.which("vulkaninfo")
        if not vulkaninfo:
            return []
        try:
            res = subprocess.run(
                [vulkaninfo, "--summary"],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            text = res.stdout or ""
            devices: list[dict[str, Any]] = []
            current: dict[str, Any] = {}
            for line in text.splitlines():
                stripped = line.strip()
                if re.match(r"^GPU\d+:", stripped):
                    if current:
                        devices.append(current)
                    current = {"gpu_tag": stripped.rstrip(":")}
                elif "=" in stripped and current:
                    k, v = [x.strip() for x in stripped.split("=", 1)]
                    current[k] = v
            if current:
                devices.append(current)
            return devices
        except Exception as exc:
            logger.debug("vulkaninfo probe failed: %s", exc)
            return []

    def _probe_os_display_adapters(
        self,
        os_name: str,
        vulkan_devices: list[dict[str, Any]],
        installed_providers: list[str],
    ) -> list[GPUInfo]:
        adapters: list[GPUInfo] = []
        dml_installed = "onnx:DmlExecutionProvider" in installed_providers
        llama_gpu_offload = "llama_cpp_gpu_offload" in installed_providers

        if os_name == "Windows":
            try:
                import winreg

                class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
                    i = 0
                    while True:
                        try:
                            sub = winreg.EnumKey(root, i)
                            i += 1
                            if not sub.isdigit():
                                continue
                            with winreg.OpenKey(root, sub) as sk:
                                desc = self._reg_val(sk, "DriverDesc")
                                if not desc:
                                    continue
                                if "microsoft basic" in str(desc).lower():
                                    continue
                                prov = str(self._reg_val(sk, "ProviderName") or "")
                                drv = str(self._reg_val(sk, "DriverVersion") or "")
                                mem_bytes = self._parse_reg_mem(sk)
                                vram_mb = int(mem_bytes // (1024 * 1024)) if mem_bytes else None

                                vendor = self._classify_vendor(f"{desc} {prov}")
                                vk_match = any(
                                    desc.lower() in str(vd.get("deviceName", "")).lower()
                                    or str(vd.get("deviceName", "")).lower() in desc.lower()
                                    for vd in vulkan_devices
                                )
                                is_igpu = any(
                                    k in desc.lower()
                                    for k in ("uhd", "iris", "hd graphics", "radeon graphics", "vega", "integrated")
                                )
                                vk_type = ""
                                for vd in vulkan_devices:
                                    if desc.lower() in str(vd.get("deviceName", "")).lower():
                                        vk_type = vd.get("deviceType", "")
                                if "INTEGRATED" in vk_type.upper():
                                    is_igpu = True

                                # Level Zero / SYCL hint on Intel
                                sycl_ok = (
                                    vendor == "Intel"
                                    and bool(os.environ.get("LEVEL_ZERO_V1_SDK_PATH") or os.environ.get("ONEAPI_ROOT"))
                                )

                                directml_ok = dml_installed and vendor in {"Intel", "AMD", "NVIDIA"}
                                # Vulkan is valid if vulkaninfo confirmed this device
                                vulkan_ok = vk_match

                                preferred = "cpu"
                                if vendor == "NVIDIA":
                                    preferred = "vulkan" if vulkan_ok else "cpu"
                                elif vulkan_ok and llama_gpu_offload:
                                    preferred = "vulkan"
                                elif directml_ok:
                                    preferred = "directml"

                                notes_parts: list[str] = []
                                if is_igpu:
                                    notes_parts.append("Integrated GPU sharing system RAM")
                                if vulkan_ok:
                                    notes_parts.append("Vulkan ICD verified")
                                if directml_ok:
                                    notes_parts.append("DirectML provider available")
                                if sycl_ok:
                                    notes_parts.append("Level Zero SDK present")
                                if vendor in {"Intel", "AMD"}:
                                    notes_parts.append("Not CUDA-compatible")

                                adapters.append(
                                    GPUInfo(
                                        index=len(adapters),
                                        vendor=vendor,
                                        name=str(desc),
                                        driver_version=drv or None,
                                        total_vram_mb=vram_mb,
                                        free_vram_mb=vram_mb,
                                        is_integrated=is_igpu,
                                        cuda_compatible=False,
                                        vulkan_supported=vulkan_ok,
                                        directml_supported=directml_ok,
                                        sycl_supported=sycl_ok,
                                        rocm_supported=False,
                                        preferred_backend=preferred,
                                        notes="; ".join(notes_parts),
                                    )
                                )
                        except OSError:
                            break
            except Exception as exc:
                logger.debug("Windows GPU registry scan failed: %s", exc)
        elif os_name == "Linux":
            for idx, vd in enumerate(vulkan_devices):
                name = str(vd.get("deviceName", "Vulkan GPU"))
                vendor = self._classify_vendor(name)
                is_igpu = "INTEGRATED" in str(vd.get("deviceType", "")).upper()
                rocm_ok = vendor == "AMD" and Path("/opt/rocm").exists()
                adapters.append(
                    GPUInfo(
                        index=idx,
                        vendor=vendor,
                        name=name,
                        driver_version=vd.get("driverInfo"),
                        is_integrated=is_igpu,
                        cuda_compatible=False,
                        vulkan_supported=True,
                        rocm_supported=rocm_ok,
                        preferred_backend="rocm" if rocm_ok else "vulkan",
                        notes="Detected via Vulkan summary on Linux.",
                    )
                )

        return adapters

    @staticmethod
    def _reg_val(key: Any, name: str) -> Any:
        import winreg

        try:
            val, _ = winreg.QueryValueEx(key, name)
            return val
        except OSError:
            return None

    @staticmethod
    def _parse_reg_mem(key: Any) -> int | None:
        raw = HardwareDetector._reg_val(key, "HardwareInformation.qwMemorySize")
        if raw is None:
            raw = HardwareDetector._reg_val(key, "HardwareInformation.MemorySize")
        if raw is None:
            return None
        if isinstance(raw, int):
            return raw
        if isinstance(raw, (bytes, bytearray)) and len(raw) in (4, 8):
            return int.from_bytes(raw, byteorder="little", signed=False)
        return None

    @staticmethod
    def _classify_vendor(text: str) -> str:
        low = text.lower()
        if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low:
            return "NVIDIA"
        if "intel" in low or "uhd" in low or "iris" in low or "arc" in low:
            return "Intel"
        if "amd" in low or "radeon" in low or re.search(r"\bati\b", low):
            return "AMD"
        if "apple" in low:
            return "Apple"
        return "Unknown"

    @staticmethod
    def _check_torch_mps() -> bool:
        try:
            import torch

            return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:
            return False

    @staticmethod
    def _compute_compatible_backends(gpus: list[GPUInfo], providers: list[str]) -> list[str]:
        backends: list[str] = []
        if any(g.cuda_compatible for g in gpus) and "torch_cuda" in providers:
            backends.append("cuda")
        if any(g.metal_supported for g in gpus):
            backends.append("metal")
        if any(g.rocm_supported for g in gpus):
            backends.append("rocm")
        if any(g.vulkan_supported for g in gpus) and (
            "llama_cpp_gpu_offload" in providers or "llama_server_binary" in providers
        ):
            backends.append("vulkan")
        if any(g.directml_supported for g in gpus) and "onnx:DmlExecutionProvider" in providers:
            backends.append("directml")
        backends.append("cpu")
        return backends
