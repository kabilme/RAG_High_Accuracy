"""CPU resource budgeting, dynamic thread allocation, and RAM-aware context sizing."""

from __future__ import annotations

from backend.app.database.schemas import HardwareSnapshot


class CPUManager:
    """Computes safe CPU thread counts and memory-conscious inference defaults."""

    def recommended_threads(self, snapshot: HardwareSnapshot, configured_threads: int = 0) -> int:
        """Pick optimal CPU threads for inference/embeddings without starving the OS."""
        if configured_threads > 0:
            return min(configured_threads, max(1, snapshot.logical_cores))
        # Prefer physical core count for BLAS/ggml GEMM throughput; keep at least 1 core free on big CPUs
        if snapshot.physical_cores >= 8:
            return max(4, snapshot.physical_cores - 1)
        if snapshot.physical_cores >= 4:
            return snapshot.physical_cores
        return max(1, snapshot.logical_cores)

    def recommended_context_window(
        self,
        snapshot: HardwareSnapshot,
        requested_ctx: int,
        model_size_mb: float,
    ) -> int:
        """Clamp context window if system RAM is constrained."""
        avail = snapshot.available_ram_mb
        headroom = avail - (model_size_mb * 1.3) - 1500
        if headroom < 512:
            return min(requested_ctx, 2048)
        if headroom < 1500:
            return min(requested_ctx, 3072)
        return requested_ctx

    def recommended_batch_size(self, snapshot: HardwareSnapshot, requested_batch: int) -> int:
        if snapshot.available_ram_mb < 4096:
            return min(requested_batch, 128)
        if snapshot.available_ram_mb < 8192:
            return min(requested_batch, 256)
        return requested_batch

