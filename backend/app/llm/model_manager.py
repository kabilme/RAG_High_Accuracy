"""GGUF model discovery, RAM/VRAM compatibility evaluation, and optimal model selection."""

from __future__ import annotations

import re
from pathlib import Path

from backend.app.config import AppSettings
from backend.app.database.schemas import HardwareSnapshot, LocalModelInfo
from backend.app.hardware.device_manager import DeviceManager


def parse_quantization(filename: str) -> str | None:
    match = re.search(r"(Q\d+_K(?:_[MSL])?|Q\d+_\d+|IQ\d+_[A-Z]+|F16|BF16)", filename, re.IGNORECASE)
    return match.group(1).upper() if match else None


class LLMModelManager:
    """Scans local GGUF models and scores compatibility with detected system resources."""

    def __init__(self, settings: AppSettings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager

    def list_local_models(self, active_model_path: str = "") -> list[LocalModelInfo]:
        llm_dir = Path(self.settings.models_dir) / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)
        snap = self.device_manager.snapshot
        gpu = self.device_manager.gpu_manager.get_primary_gpu(snap)

        candidates: list[Path] = sorted(llm_dir.rglob("*.gguf"))
        # Include explicitly configured external path if valid
        if self.settings.llm_model_path:
            cfg_p = Path(self.settings.llm_model_path)
            if cfg_p.exists() and cfg_p.suffix.lower() == ".gguf" and cfg_p.resolve() not in {c.resolve() for c in candidates}:
                candidates.insert(0, cfg_p)

        active_resolved = str(Path(active_model_path).resolve()) if active_model_path and Path(active_model_path).exists() else ""
        models: list[LocalModelInfo] = []

        for path in candidates:
            size_mb, est_ram, est_vram = self.device_manager.memory_manager.estimate_gguf_footprint(
                path, self.settings.context_window
            )
            fits_ram, ram_msg = self.device_manager.memory_manager.check_model_fits_system(
                path, snap, self.settings.context_window
            )
            layers = self.device_manager.gpu_manager.estimate_gpu_layers(
                model_size_mb=size_mb,
                context_window=self.settings.context_window,
                gpu=gpu,
                requested_layers=-1,
            )
            avail_vram = (gpu.free_vram_mb or gpu.total_vram_mb or 0) if gpu else 0
            fits_vram = bool(gpu and layers >= 99 and avail_vram >= est_vram)
            rec_ctx = self.device_manager.cpu_manager.recommended_context_window(
                snap, self.settings.context_window, size_mb
            )

            if not fits_ram:
                suitability = "too_large"
            elif fits_vram:
                suitability = "optimal"
            elif layers > 0:
                suitability = "partial_gpu"
            else:
                suitability = "good_cpu"

            quant = parse_quantization(path.name)
            notes = ram_msg
            if quant == "Q4_K_M":
                notes += " Balanced Q4_K_M quantization."

            models.append(
                LocalModelInfo(
                    name=path.name,
                    path=str(path),
                    size_mb=size_mb,
                    quantization=quant,
                    estimated_ram_mb=est_ram,
                    estimated_vram_mb=est_vram,
                    fits_ram=fits_ram,
                    fits_vram=fits_vram,
                    recommended_gpu_layers=layers,
                    recommended_context=rec_ctx,
                    suitability=suitability,
                    notes=notes,
                    active=bool(active_resolved and str(path.resolve()) == active_resolved),
                )
            )
        return models

    def select_best_model(self) -> LocalModelInfo | None:
        """Select configured GGUF if valid, otherwise pick best fitting local Q4_K_M / GGUF."""
        if self.settings.llm_model_path:
            p = Path(self.settings.llm_model_path)
            if p.exists() and p.is_file():
                all_models = self.list_local_models(str(p))
                for m in all_models:
                    if Path(m.path).resolve() == p.resolve():
                        if m.fits_ram:
                            return m
                        break

        models = [m for m in self.list_local_models() if m.fits_ram]
        if not models:
            return None

        priority = {"optimal": 3, "partial_gpu": 2, "good_cpu": 1, "too_large": 0}
        models.sort(
            key=lambda m: (
                priority.get(m.suitability, 0),
                1 if m.quantization == "Q4_K_M" else 0,
                -m.size_mb,  # Prefer fast, memory-efficient model unless user selects larger
            ),
            reverse=True,
        )
        return models[0]

