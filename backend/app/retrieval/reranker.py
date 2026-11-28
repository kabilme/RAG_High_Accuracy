"""Cross-encoder reranking engine with GPU/DirectML/MPS acceleration and CPU fallback."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import AppSettings
from backend.app.embeddings.device_selector import ModelDeviceSelector
from backend.app.embeddings.model_manager import resolve_local_model_path
from backend.app.hardware.device_manager import DeviceManager
from backend.app.hardware.gpu_manager import GPUManager

logger = logging.getLogger(__name__)


class OnnxCrossEncoder:
    """ONNX Runtime cross-encoder supporting DirectML GPU and CPU."""

    def __init__(self, model_dir: Path, onnx_file: Path, providers: list[str]) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=providers)
        self.active_providers = self.session.get_providers()
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del show_progress_bar
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        scores: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            q_list = [p[0] for p in batch]
            d_list = [p[1] for p in batch]
            encoded = self.tokenizer(
                q_list,
                d_list,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            ort_inputs = {
                name: encoded[name].astype(np.int64)
                for name in self.input_names
                if name in encoded
            }
            logits = self.session.run(None, ort_inputs)[0]
            if logits.ndim == 2 and logits.shape[1] == 1:
                batch_scores = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                batch_scores = logits[:, 1]
            else:
                batch_scores = logits.reshape(-1)
            scores.extend(float(x) for x in batch_scores)
        return np.asarray(scores, dtype=np.float32)


class CrossEncoderReranker:
    """Hardware-aware local cross-encoder reranker evaluating (query, passage) pairs."""

    def __init__(self, settings: AppSettings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self.selector = ModelDeviceSelector(device_manager)
        self.model: Any = None
        self.model_id: str = settings.reranker_model
        self.active_device: str = "uninitialized"
        self.active_backend: str = "uninitialized"
        self.last_error: str | None = None
        self._lock = threading.RLock()

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.model is not None or not self.settings.reranker_enabled:
                return
            self.load(self.settings.reranker_model)

    def reload(self, model_id: str | None = None) -> None:
        with self._lock:
            self.unload()
            if self.settings.reranker_enabled:
                self.load(model_id or self.settings.reranker_model)

    def unload(self) -> None:
        with self._lock:
            self.model = None
            self.active_device = "uninitialized"
            self.device_manager.memory_manager.cleanup_memory()

    def load(self, model_id: str | None = None) -> None:
        target_id = model_id or self.settings.reranker_model
        models_root = Path(self.settings.models_dir) / "reranker"
        resolved = resolve_local_model_path(models_root, target_id)
        device, backend = self.selector.select_device("reranker")
        offline = self.settings.offline_only and Path(resolved).exists()

        def try_gpu():
            if backend == "onnxruntime-directml":
                mpath = Path(resolved)
                onnx_file = next(
                    (p for p in [mpath / "onnx" / "model.onnx", mpath / "model.onnx"] if p.exists()),
                    None,
                )
                if onnx_file is None:
                    raise RuntimeError(
                        f"ONNX weights not found in '{resolved}'; falling back to PyTorch CPU."
                    )
                ce = OnnxCrossEncoder(
                    mpath,
                    onnx_file,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
                if "DmlExecutionProvider" not in ce.active_providers:
                    raise RuntimeError("DirectML provider inactive for reranker.")
                _ = ce.predict([("probe query", "probe document")], batch_size=1)
                return ce, "dml", "onnxruntime-directml"

            from sentence_transformers import CrossEncoder

            ce = CrossEncoder(resolved, device=device, local_files_only=offline)
            return ce, device, backend

        def run_cpu():
            from sentence_transformers import CrossEncoder

            try:
                ce = CrossEncoder(resolved, device="cpu", local_files_only=True)
            except Exception:
                if self.settings.offline_only and Path(resolved).exists():
                    raise
                ce = CrossEncoder(resolved, device="cpu", local_files_only=False)
            return ce, "cpu", "pytorch-cpu"

        allow_gpu = device != "cpu"
        (loaded, used_dev, used_backend), used_fb, fb_reason = (
            self.device_manager.fallback_controller.run_with_fallback(
                component="reranker",
                gpu_fn=try_gpu,
                cpu_fn=run_cpu,
                allow_gpu=allow_gpu,
            )
        )
        self.model = loaded
        self.model_id = target_id
        self.active_device = used_dev
        self.active_backend = used_backend
        self.last_error = fb_reason
        if "reranker" in self.device_manager.plans:
            plan = self.device_manager.plans["reranker"]
            plan.selected_device = used_dev
            plan.backend = used_backend
            plan.fallback_used = used_fb
            plan.fallback_reason = fb_reason
            plan.status = "cpu_fallback" if used_fb else "ready"
        logger.info(
            "Reranker '%s' ready (device=%s, backend=%s)",
            self.model_id,
            self.active_device,
            self.active_backend,
        )

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score (query, passage) pairs and filter clearly irrelevant items."""
        if not candidates:
            return []
        limit = top_k or self.settings.rerank_top_k
        if not self.settings.reranker_enabled:
            return candidates[:limit]

        with self._lock:
            self.ensure_loaded()
            pairs = [(query, c["text"]) for c in candidates]
            batch_size = self.settings.reranker_batch_size
            try:
                raw_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            except Exception as exc:
                if GPUManager.is_oom_error(exc) and self.active_device != "cpu":
                    self.device_manager.fallback_controller.record_gpu_failure("reranker", exc)
                    self.unload()
                    self.device_manager.plans["reranker"].selected_device = "cpu"
                    self.load(self.model_id)
                    raw_scores = self.model.predict(pairs, batch_size=min(batch_size, 8), show_progress_bar=False)
                else:
                    raise

        scores = [float(s) for s in np.asarray(raw_scores).reshape(-1)]
        scored: list[dict[str, Any]] = []
        for cand, sc in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = round(sc, 4)
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        # Keep top_k, filtering clearly irrelevant negative tail only when strong matches exist
        top_score = scored[0]["rerank_score"]
        filtered: list[dict[str, Any]] = []
        for item in scored[:limit]:
            sc = item["rerank_score"]
            if sc >= self.settings.min_relevance_threshold or len(filtered) == 0:
                # Also drop candidates far below a high-confidence top match (> 8 logit gap)
                if len(filtered) >= 2 and top_score > 1.0 and (top_score - sc) > 8.0:
                    continue
                filtered.append(item)
        return filtered

