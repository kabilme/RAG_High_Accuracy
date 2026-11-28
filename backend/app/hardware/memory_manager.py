"""System and device memory estimation, cleanup, and model footprint validation."""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from backend.app.database.schemas import HardwareSnapshot

logger = logging.getLogger(__name__)


class MemoryManager:
    """Estimates model RAM/VRAM footprints and releases unused model memory."""

    def estimate_gguf_footprint(
        self,
        model_path: str | Path,
        context_window: int = 4096,
    ) -> tuple[float, float, float]:
        """Estimate (file_size_mb, estimated_ram_mb, estimated_vram_mb) for a GGUF file."""
        path = Path(model_path)
        if not path.exists():
            return 0.0, 0.0, 0.0
        size_mb = path.stat().st_size / (1024 * 1024)
        kv_cache_mb = max(200.0, (context_window / 4096.0) * 420.0)
        ram_mb = size_mb * 1.25 + kv_cache_mb + 350.0
        vram_mb = size_mb * 1.15 + kv_cache_mb
        return round(size_mb, 1), round(ram_mb, 1), round(vram_mb, 1)

    def check_model_fits_system(
        self,
        model_path: str | Path,
        snapshot: HardwareSnapshot,
        context_window: int = 4096,
    ) -> tuple[bool, str]:
        """Verify model does not exceed available system RAM."""
        size_mb, ram_mb, _ = self.estimate_gguf_footprint(model_path, context_window)
        if size_mb <= 0:
            return False, "Model file does not exist or is empty."
        # Leave at least 1 GB for OS + FastAPI + vector/embedding services
        if ram_mb > max(snapshot.available_ram_mb, snapshot.total_ram_mb * 0.85) - 1024:
            return False, (
                f"Model requires ~{ram_mb:.0f} MB RAM, exceeding safe system limit "
                f"(available: {snapshot.available_ram_mb} MB)."
            )
        return True, "Fits comfortably in system memory."

    def cleanup_memory(self) -> None:
        """Force garbage collection and clear GPU allocator caches if loaded."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

