"""Local embedding model loader supporting PyTorch (CUDA/MPS/CPU) and ONNX DirectML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import AppSettings
from backend.app.embeddings.device_selector import ModelDeviceSelector
from backend.app.hardware.device_manager import DeviceManager

logger = logging.getLogger(__name__)


def resolve_local_model_path(base_dir: Path, model_id: str) -> str:
    """Prefer local folder inside models/embeddings or models/reranker before HF cache."""
    sanitized = model_id.replace("/", "--")
    for candidate in [
        base_dir / sanitized,
        base_dir / model_id.split("/")[-1],
        base_dir / model_id,
    ]:
        if candidate.exists() and any(candidate.iterdir()):
            return str(candidate)
    return model_id


class OnnxEmbeddingModel:
    """Lightweight ONNX Runtime embedding wrapper supporting DirectML GPU and CPU."""

    def __init__(self, model_dir: Path, onnx_file: Path, providers: list[str]) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # DirectML works best without mem_pattern conflicts on certain dynamic shapes
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=providers)
        self.active_providers = self.session.get_providers()
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self._dim: int | None = None

    def get_sentence_embedding_dimension(self) -> int:
        if self._dim is None:
            vec = self.encode(["dimension probe"], batch_size=1, normalize_embeddings=True)
            self._dim = int(vec.shape[1])
        return self._dim

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del show_progress_bar
        if not texts:
            return np.zeros((0, self._dim or 384), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            ort_inputs: dict[str, Any] = {}
            for name in self.input_names:
                if name in encoded:
                    ort_inputs[name] = encoded[name].astype(np.int64)
            outputs = self.session.run(None, ort_inputs)
            token_emb = outputs[0]  # (B, seq_len, hidden)
            mask = encoded["attention_mask"].astype(np.float32)
            # Mean pooling (matches all-MiniLM / e5 / modern BGE; BGE also works strongly with mean or CLS)
            mask_exp = np.expand_dims(mask, axis=-1)
            summed = np.sum(token_emb * mask_exp, axis=1)
            counts = np.clip(np.sum(mask_exp, axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
            if normalize_embeddings:
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, a_min=1e-12, a_max=None)
            all_vecs.append(pooled.astype(np.float32))
        return np.vstack(all_vecs)


class EmbeddingModelManager:
    """Loads and swaps local embedding models with automatic GPU-to-CPU fallback."""

    def __init__(self, settings: AppSettings, device_manager: DeviceManager) -> None:
        self.settings = settings
        self.device_manager = device_manager
        self.selector = ModelDeviceSelector(device_manager)
        self.model: Any = None
        self.model_id: str = settings.embedding_model
        self.active_device: str = "uninitialized"
        self.active_backend: str = "uninitialized"
        self.dimension: int = 0
        self.last_error: str | None = None

    def load(self, model_id: str | None = None) -> None:
        target_id = model_id or self.settings.embedding_model
        models_root = Path(self.settings.models_dir) / "embeddings"
        resolved = resolve_local_model_path(models_root, target_id)

        device, backend = self.selector.select_device("embedding")
        offline = self.settings.offline_only and Path(resolved).exists()

        def try_gpu():
            if backend == "onnxruntime-directml":
                model_path = Path(resolved)
                onnx_candidates = [model_path / "onnx" / "model.onnx", model_path / "model.onnx"]
                onnx_file = next((p for p in onnx_candidates if p.exists()), None)
                if onnx_file is None:
                    raise RuntimeError(
                        f"ONNX weights not found in '{resolved}'; falling back to PyTorch CPU."
                    )
                onnx_mod = OnnxEmbeddingModel(
                    model_path,
                    onnx_file,
                    providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                )
                if "DmlExecutionProvider" not in onnx_mod.active_providers:
                    raise RuntimeError("DirectML execution provider was not activated by ONNX Runtime.")
                # Warmup verify
                _ = onnx_mod.get_sentence_embedding_dimension()
                return onnx_mod, "dml", "onnxruntime-directml"

            from sentence_transformers import SentenceTransformer

            st = SentenceTransformer(resolved, device=device, local_files_only=offline)
            return st, device, backend

        def run_cpu():
            from sentence_transformers import SentenceTransformer

            # Try local first; if not cached and offline_only=False, allow initial download
            try:
                st = SentenceTransformer(resolved, device="cpu", local_files_only=True)
            except Exception:
                if self.settings.offline_only and Path(resolved).exists():
                    raise
                st = SentenceTransformer(resolved, device="cpu", local_files_only=False)
            return st, "cpu", "pytorch-cpu"

        allow_gpu = device != "cpu"
        try:
            (loaded_model, used_dev, used_backend), used_fallback, fb_reason = (
                self.device_manager.fallback_controller.run_with_fallback(
                    component="embedding",
                    gpu_fn=try_gpu,
                    cpu_fn=run_cpu,
                    allow_gpu=allow_gpu,
                )
            )
            self.model = loaded_model
            self.model_id = target_id
            self.active_device = used_dev
            self.active_backend = used_backend
            dim_fn = getattr(self.model, "get_embedding_dimension", None) or getattr(
                self.model, "get_sentence_embedding_dimension"
            )
            self.dimension = int(dim_fn())
            self.last_error = fb_reason
            if used_fallback and "embedding" in self.device_manager.plans:
                plan = self.device_manager.plans["embedding"]
                plan.selected_device = used_dev
                plan.backend = used_backend
                plan.fallback_used = True
                plan.fallback_reason = fb_reason
                plan.status = "cpu_fallback"
            elif "embedding" in self.device_manager.plans:
                plan = self.device_manager.plans["embedding"]
                plan.selected_device = used_dev
                plan.backend = used_backend
                plan.status = "ready"
            logger.info(
                "Embedding model '%s' ready (dim=%d, device=%s, backend=%s)",
                self.model_id,
                self.dimension,
                self.active_device,
                self.active_backend,
            )
        except Exception as exc:
            self.last_error = str(exc)
            if "embedding" in self.device_manager.plans:
                self.device_manager.plans["embedding"].status = "error"
                self.device_manager.plans["embedding"].error_message = str(exc)
            logger.error("Failed to load embedding model '%s': %s", target_id, exc)
            raise

    def unload(self) -> None:
        self.model = None
        self.active_device = "uninitialized"
        self.device_manager.memory_manager.cleanup_memory()

