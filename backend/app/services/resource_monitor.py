"""Real-time hardware utilization, storage, model status, and job telemetry monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psutil

from backend.app.config import AppSettings
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.database.vector_store import LocalVectorStore
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.hardware.device_manager import DeviceManager
from backend.app.llm.llama_engine import LlamaEngine
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.reranker import CrossEncoderReranker


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


class ResourceMonitor:
    """Aggregates live hardware, model, index, and storage metrics for the dashboard."""

    def __init__(
        self,
        settings: AppSettings,
        device_manager: DeviceManager,
        db: SQLiteManager,
        vector_store: LocalVectorStore,
        bm25: BM25Retriever,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker,
        llama_engine: LlamaEngine,
    ) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self.db = db
        self.vector_store = vector_store
        self.bm25 = bm25
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.llama_engine = llama_engine

    def get_dashboard_telemetry(self) -> dict[str, Any]:
        snap = self.device_manager.snapshot
        cpu_pct = float(psutil.cpu_percent(interval=0.05))
        mem = psutil.virtual_memory()
        gpu_sample = self.device_manager.gpu_manager.sample_utilization(snap)
        db_stats = self.db.count_stats()
        jobs = self.db.list_jobs(limit=15)
        active_jobs = [j.model_dump() for j in jobs if j.status in {"queued", "processing"}]

        primary_gpu = self.device_manager.gpu_manager.get_primary_gpu(snap)
        plans = self.device_manager.plans or self.device_manager.build_execution_plans()

        return {
            "app_name": self.settings.app_name,
            "execution_mode": self.settings.execution_mode,
            "hardware": {
                "os_name": snap.os_name,
                "os_version": snap.os_version,
                "cpu_model": snap.cpu_model,
                "physical_cores": snap.physical_cores,
                "logical_cores": snap.logical_cores,
                "cpu_utilization_pct": cpu_pct,
                "total_ram_mb": int(mem.total // (1024 * 1024)),
                "available_ram_mb": int(mem.available // (1024 * 1024)),
                "ram_utilization_pct": float(mem.percent),
                "gpu_available": snap.gpu_available,
                "primary_gpu": primary_gpu.model_dump() if primary_gpu else None,
                "gpus": [g.model_dump() for g in snap.gpus],
                "gpu_utilization_pct": gpu_sample.get("gpu_utilization_pct"),
                "vram_used_mb": gpu_sample.get("vram_used_mb"),
                "vram_total_mb": gpu_sample.get("vram_total_mb"),
                "compatible_backends": snap.compatible_backends,
            },
            "models": {
                "llm": {
                    "model_name": self.llama_engine.active_model_name or "Not loaded",
                    "status": self.llama_engine.status,
                    "device": self.llama_engine.active_device,
                    "backend": self.llama_engine.active_backend,
                    "gpu_layers": self.llama_engine.active_gpu_layers,
                    "threads": self.llama_engine.active_threads,
                    "context_window": self.llama_engine.active_context_window,
                    "error": self.llama_engine.last_error,
                },
                "embedding": {
                    "model_name": self.embedding_service.manager.model_id,
                    "status": plans["embedding"].status if "embedding" in plans else "uninitialized",
                    "device": self.embedding_service.active_device,
                    "backend": self.embedding_service.active_backend,
                    "dimension": self.embedding_service.manager.dimension,
                    "error": self.embedding_service.manager.last_error,
                },
                "reranker": {
                    "model_name": self.reranker.model_id,
                    "enabled": self.settings.reranker_enabled,
                    "status": plans["reranker"].status if "reranker" in plans else "uninitialized",
                    "device": self.reranker.active_device,
                    "backend": self.reranker.active_backend,
                    "error": self.reranker.last_error,
                },
            },
            "index": {
                **db_stats,
                "vector_count": self.vector_store.count_vectors(),
                "bm25_count": self.bm25.count(),
                "storage_used_mb": _dir_size_mb(Path(self.settings.storage_dir)),
                "models_used_mb": _dir_size_mb(Path(self.settings.models_dir)),
                "disk_free_gb": snap.storage_free_gb,
            },
            "active_jobs": active_jobs,
            "recent_jobs": [j.model_dump() for j in jobs],
            "fallback": self.device_manager.fallback_controller.summary(),
        }

