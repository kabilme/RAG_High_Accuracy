"""Local embedding generation service with normalization, caching, and OOM fallback."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np

from backend.app.config import AppSettings
from backend.app.embeddings.model_manager import EmbeddingModelManager
from backend.app.hardware.device_manager import DeviceManager
from backend.app.hardware.gpu_manager import GPUManager

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generates normalized vector embeddings for documents and queries locally."""

    def __init__(self, settings: AppSettings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self.manager = EmbeddingModelManager(settings, device_manager)
        self._lock = threading.RLock()
        self._query_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._max_cache_size = 512

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.manager.model is None:
                self.manager.load(self.settings.embedding_model)

    def reload(self, new_model: str | None = None) -> None:
        with self._lock:
            self._query_cache.clear()
            self.manager.unload()
            self.manager.load(new_model or self.settings.embedding_model)

    @property
    def model_id(self) -> str:
        return self.manager.model_id

    @property
    def dimension(self) -> int:
        self.ensure_loaded()
        return self.manager.dimension

    @property
    def active_device(self) -> str:
        return self.manager.active_device

    @property
    def active_backend(self) -> str:
        return self.manager.active_backend

    def _format_texts(self, texts: list[str], is_query: bool) -> list[str]:
        mid = self.manager.model_id.lower()
        if "bge-" in mid and is_query:
            return [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        if "e5-" in mid:
            prefix = "query: " if is_query else "passage: "
            return [f"{prefix}{t}" for t in texts]
        return texts

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self.ensure_loaded()
        formatted = self._format_texts(texts, is_query=False)
        batch_size = self.settings.embedding_batch_size
        return self._encode_with_recovery(formatted, batch_size=batch_size)

    def embed_query(self, query: str) -> list[float]:
        self.ensure_loaded()
        key = (self.manager.model_id, query)
        with self._lock:
            if key in self._query_cache:
                self._query_cache.move_to_end(key)
                return self._query_cache[key]

        formatted = self._format_texts([query], is_query=True)
        vec = self._encode_with_recovery(formatted, batch_size=1)[0]

        with self._lock:
            self._query_cache[key] = vec
            if len(self._query_cache) > self._max_cache_size:
                self._query_cache.popitem(last=False)
        return vec

    def _encode_with_recovery(self, texts: list[str], batch_size: int) -> list[list[float]]:
        with self._lock:
            try:
                arr = self.manager.model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return np.asarray(arr, dtype=np.float32).tolist()
            except Exception as exc:
                if GPUManager.is_oom_error(exc) and batch_size > 4:
                    logger.warning("Embedding OOM/error at batch=%d; retrying with batch=4", batch_size)
                    self.device_manager.memory_manager.cleanup_memory()
                    try:
                        arr = self.manager.model.encode(
                            texts,
                            batch_size=4,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        )
                        return np.asarray(arr, dtype=np.float32).tolist()
                    except Exception as exc2:
                        exc = exc2

                # Fall back to CPU if currently on GPU
                if self.manager.active_device != "cpu":
                    self.device_manager.fallback_controller.record_gpu_failure("embedding", exc)
                    self.manager.unload()
                    self.device_manager.plans["embedding"].selected_device = "cpu"
                    self.device_manager.plans["embedding"].backend = "pytorch-cpu"
                    self.manager.load(self.manager.model_id)
                    arr = self.manager.model.encode(
                        texts,
                        batch_size=min(batch_size, 16),
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    return np.asarray(arr, dtype=np.float32).tolist()
                raise

