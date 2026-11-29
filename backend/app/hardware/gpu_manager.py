"""GPU capability evaluation, memory budgeting, layer allocation, and OOM detection."""

from __future__ import annotations

import logging
import shutil
import subprocess

from backend.app.database.schemas import GPUInfo, HardwareSnapshot

logger = logging.getLogger(__name__)


OOM_INDICATORS = (
    "out of memory",
    "cuda error",
    "cublas",
    "vk::outofdevicememory",
    "vulkan",
    "failed to allocate",
    "insufficient memory",
    "not enough memory",
    "ggml_backend_vk",
    "dml",
)


class GPUManager:
    """Manages GPU eligibility, dynamic layer estimation, and live VRAM telemetry."""

    def get_primary_gpu(self, snapshot: HardwareSnapshot) -> GPUInfo | None:
        """Return highest-capability GPU (discrete CUDA/ROCm/Metal preferred over iGPU)."""
        if not snapshot.gpus:
            return None

        def score(gpu: GPUInfo) -> tuple[int, int, int]:
            return (
                1 if gpu.cuda_compatible else 0,
                0 if gpu.is_integrated else 1,
                gpu.total_vram_mb or 0,
            )

        return sorted(snapshot.gpus, key=score, reverse=True)[0]

    def estimate_gpu_layers(
        self,
        model_size_mb: float,
        context_window: int,
        gpu: GPUInfo | None,
        requested_layers: int = -1,
    ) -> int:
        """Calculate safe GPU layer allocation without blindly exhausting VRAM.

        Returns 0 for CPU-only, or positive layer count / 999 for full offload.
        """
        if requested_layers == 0 or gpu is None:
            return 0
        if not (gpu.cuda_compatible or gpu.vulkan_supported or gpu.metal_supported or gpu.rocm_supported):
            return 0

        if requested_layers > 0:
            return requested_layers

        # Estimate runtime footprint: weights + KV cache + compute buffer overhead
        kv_overhead_mb = max(256.0, (context_window / 4096.0) * 450.0)
        required_mb = model_size_mb * 1.18 + kv_overhead_mb

        avail_vram = gpu.free_vram_mb or gpu.total_vram_mb
        if avail_vram is None:
            # Unknown VRAM: conservative partial offload for iGPUs, moderate for dGPU
            return 12 if gpu.is_integrated else 24

        # Integrated GPUs report shared/aperture memory; never exceed safe fraction
        usable_vram = avail_vram * (0.65 if gpu.is_integrated else 0.85)
        if usable_vram < 512:
            return 0

        if usable_vram >= required_mb:
            # Full offload possible (llama.cpp caps at actual model layer count)
            return 99

        # Partial offload proportional to available VRAM
        ratio = max(0.0, (usable_vram - kv_overhead_mb * 0.5) / max(model_size_mb, 1.0))
        if ratio < 0.18:
            return 0
        # Typical 1.5B–8B transformer has 28–36 layers
        estimated_layers = max(4, min(32, int(32 * ratio)))
        return estimated_layers

    def sample_utilization(self, snapshot: HardwareSnapshot) -> dict[str, float | None]:
        """Query live GPU utilization (%) and VRAM used/total (MB) safely."""
        primary = self.get_primary_gpu(snapshot)
        if primary is None:
            return {"gpu_utilization_pct": None, "vram_used_mb": None, "vram_total_mb": None}

        if primary.vendor == "NVIDIA":
            smi = shutil.which("nvidia-smi")
            if smi:
                try:
                    out = subprocess.check_output(
                        [
                            smi,
                            f"--id={primary.index}",
                            "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=3,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
                    return {
                        "gpu_utilization_pct": float(parts[0]),
                        "vram_used_mb": float(parts[1]),
                        "vram_total_mb": float(parts[2]),
                    }
                except Exception:
                    pass

        return {
            "gpu_utilization_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": float(primary.total_vram_mb) if primary.total_vram_mb else None,
        }

    @staticmethod
    def is_oom_error(error: Exception | str) -> bool:
        """Detect GPU/VRAM out-of-memory or backend device failure messages."""
        msg = str(error).lower()
        return any(ind in msg for ind in OOM_INDICATORS)

