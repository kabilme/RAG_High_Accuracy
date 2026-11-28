"""Centralized device manager coordinating HardwareDetector, GPU/CPU managers, and fallback."""

from __future__ import annotations

import logging
from typing import Literal

from backend.app.config import AppSettings
from backend.app.database.schemas import ComponentExecutionPlan, HardwareSnapshot
from backend.app.hardware.cpu_manager import CPUManager
from backend.app.hardware.fallback_controller import FallbackController
from backend.app.hardware.gpu_manager import GPUManager
from backend.app.hardware.hardware_detector import HardwareDetector
from backend.app.hardware.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


class DeviceManager:
    """Computes execution plans for LLM, embeddings, and reranker across GPU/CPU policies."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.detector = HardwareDetector(settings.models_dir, settings.storage_dir)
        self.gpu_manager = GPUManager()
        self.cpu_manager = CPUManager()
        self.memory_manager = MemoryManager()
        self.fallback_controller = FallbackController(max_gpu_retries=2)
        self._snapshot: HardwareSnapshot | None = None
        self.plans: dict[str, ComponentExecutionPlan] = {}

    def refresh_hardware(self) -> HardwareSnapshot:
        self._snapshot = self.detector.detect()
        logger.info(
            "Hardware detected: OS=%s CPU=%s (%d cores) RAM=%dMB GPUs=%d Backends=%s",
            self._snapshot.os_name,
            self._snapshot.cpu_model,
            self._snapshot.logical_cores,
            self._snapshot.total_ram_mb,
            len(self._snapshot.gpus),
            self._snapshot.compatible_backends,
        )
        return self._snapshot

    @property
    def snapshot(self) -> HardwareSnapshot:
        if self._snapshot is None:
            return self.refresh_hardware()
        return self._snapshot

    def build_execution_plans(self, model_size_mb: float = 1200.0) -> dict[str, ComponentExecutionPlan]:
        snap = self.snapshot
        mode = self.settings.execution_mode
        threads = self.cpu_manager.recommended_threads(snap, self.settings.cpu_threads)
        ctx = self.cpu_manager.recommended_context_window(
            snap, self.settings.context_window, model_size_mb
        )
        batch = self.cpu_manager.recommended_batch_size(snap, self.settings.batch_size)
        primary_gpu = self.gpu_manager.get_primary_gpu(snap)

        llm_plan = self._plan_llm(mode, snap, primary_gpu, model_size_mb, threads, ctx, batch)
        emb_plan = self._plan_torch_or_onnx("embedding", mode, self.settings.embedding_device, snap, primary_gpu, threads, self.settings.embedding_batch_size)
        rerank_plan = self._plan_torch_or_onnx("reranker", mode, self.settings.reranker_device, snap, primary_gpu, threads, self.settings.reranker_batch_size)

        self.plans = {
            "llm": llm_plan,
            "embedding": emb_plan,
            "reranker": rerank_plan,
        }
        return self.plans

    def _plan_llm(
        self,
        mode: str,
        snap: HardwareSnapshot,
        gpu,
        model_size_mb: float,
        threads: int,
        ctx: int,
        batch: int,
    ) -> ComponentExecutionPlan:
        if mode == "cpu_only" or self.settings.gpu_layers == 0 or not self.fallback_controller.should_try_gpu("llm"):
            fb_reason = (
                "Explicitly configured cpu_only mode."
                if mode == "cpu_only"
                else self.fallback_controller.get_state("llm").last_error
            )
            return ComponentExecutionPlan(
                component="llm",
                requested_mode=mode,
                selected_device="cpu",
                backend="llama.cpp-cpu",
                fallback_used=bool(fb_reason and mode != "cpu_only"),
                fallback_reason=fb_reason,
                gpu_layers=0,
                threads=threads,
                batch_size=batch,
                context_window=ctx,
                status="cpu_fallback" if (fb_reason and mode != "cpu_only") else "ready",
            )

        has_llama_gpu = (
            "llama_cpp_gpu_offload" in snap.installed_inference_providers
            or "llama_server_binary" in snap.installed_inference_providers
        )
        if gpu and has_llama_gpu:
            layers = self.gpu_manager.estimate_gpu_layers(
                model_size_mb=model_size_mb,
                context_window=ctx,
                gpu=gpu,
                requested_layers=self.settings.gpu_layers,
            )
            if layers > 0:
                if gpu.cuda_compatible:
                    backend = "llama.cpp-cuda"
                    device = f"cuda:{gpu.index}"
                elif gpu.metal_supported:
                    backend = "llama.cpp-metal"
                    device = "mps"
                elif gpu.rocm_supported:
                    backend = "llama.cpp-rocm"
                    device = f"rocm:{gpu.index}"
                elif gpu.vulkan_supported:
                    backend = "llama.cpp-vulkan"
                    device = f"vulkan:{gpu.index}"
                else:
                    backend = "llama.cpp-cpu"
                    device = "cpu"
                    layers = 0

                if layers > 0:
                    return ComponentExecutionPlan(
                        component="llm",
                        requested_mode=mode,
                        selected_device=device,
                        backend=backend,
                        gpu_layers=layers,
                        threads=threads,
                        batch_size=batch,
                        context_window=ctx,
                        status="ready",
                    )

        return ComponentExecutionPlan(
            component="llm",
            requested_mode=mode,
            selected_device="cpu",
            backend="llama.cpp-cpu",
            fallback_used=False,
            fallback_reason="No compatible GPU offload backend verified; using optimized CPU mode.",
            gpu_layers=0,
            threads=threads,
            batch_size=batch,
            context_window=ctx,
            status="ready",
        )

    def _plan_torch_or_onnx(
        self,
        component: Literal["embedding", "reranker"],
        mode: str,
        explicit_device: str,
        snap: HardwareSnapshot,
        gpu,
        threads: int,
        batch_size: int,
    ) -> ComponentExecutionPlan:
        if mode == "cpu_only" or explicit_device == "cpu" or not self.fallback_controller.should_try_gpu(component):
            return ComponentExecutionPlan(
                component=component,
                requested_mode=mode,
                selected_device="cpu",
                backend="pytorch-cpu",
                gpu_layers=0,
                threads=threads,
                batch_size=batch_size,
                status="ready",
            )

        providers = snap.installed_inference_providers

        if (explicit_device in {"auto", "cuda"}) and "torch_cuda" in providers and gpu and gpu.cuda_compatible:
            return ComponentExecutionPlan(
                component=component,
                requested_mode=mode,
                selected_device=f"cuda:{gpu.index}",
                backend="pytorch-cuda",
                threads=threads,
                batch_size=batch_size,
                status="ready",
            )

        if (explicit_device in {"auto", "mps"}) and "torch_mps" in providers:
            return ComponentExecutionPlan(
                component=component,
                requested_mode=mode,
                selected_device="mps",
                backend="pytorch-mps",
                threads=threads,
                batch_size=batch_size,
                status="ready",
            )

        # Windows GPU acceleration via DirectML ONNX provider for discrete GPUs (or when gpu_preferred / explicit dml)
        # Integrated GPUs share memory bandwidth and are reserved for LLM Vulkan offload in 'auto' mode.
        use_dml = (
            "onnx:DmlExecutionProvider" in providers
            and gpu
            and gpu.directml_supported
            and (explicit_device == "dml" or mode == "gpu_preferred" or not gpu.is_integrated)
        )
        if explicit_device in {"auto", "dml"} and use_dml:
            return ComponentExecutionPlan(
                component=component,
                requested_mode=mode,
                selected_device="dml",
                backend="onnxruntime-directml",
                threads=threads,
                batch_size=batch_size,
                status="ready",
            )

        return ComponentExecutionPlan(
            component=component,
            requested_mode=mode,
            selected_device="cpu",
            backend="pytorch-cpu",
            threads=threads,
            batch_size=batch_size,
            status="ready",
        )

