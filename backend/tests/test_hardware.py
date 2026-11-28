"""Tests for hardware detection, GPU/CPU budgeting, and automatic GPU-to-CPU fallback."""

from __future__ import annotations

from backend.app.config import AppSettings
from backend.app.database.schemas import GPUInfo, HardwareSnapshot
from backend.app.hardware.cpu_manager import CPUManager
from backend.app.hardware.device_manager import DeviceManager
from backend.app.hardware.fallback_controller import FallbackController
from backend.app.hardware.gpu_manager import GPUManager
from backend.app.hardware.hardware_detector import HardwareDetector


def test_hardware_detection_fields(isolated_settings: AppSettings) -> None:
    detector = HardwareDetector(isolated_settings.models_dir, isolated_settings.storage_dir)
    snap = detector.detect()
    assert snap.os_name in {"Windows", "Linux", "Darwin"}
    assert snap.cpu_model
    assert snap.logical_cores >= 1
    assert snap.total_ram_mb > 0
    assert snap.available_ram_mb > 0
    assert snap.storage_total_gb > 0
    assert "cpu" in snap.compatible_backends
    # Verify Intel/AMD GPUs are never falsely flagged as CUDA-compatible
    for gpu in snap.gpus:
        if gpu.vendor in {"Intel", "AMD"}:
            assert gpu.cuda_compatible is False


def test_vendor_classification_not_confused_by_corporation() -> None:
    assert HardwareDetector._classify_vendor("Intel(R) UHD Graphics 730 Intel Corporation") == "Intel"
    assert HardwareDetector._classify_vendor("AMD Radeon RX 7800 XT") == "AMD"
    assert HardwareDetector._classify_vendor("NVIDIA GeForce RTX 4070") == "NVIDIA"


def test_fallback_controller_circuit_breaker_and_cpu_retry() -> None:
    fc = FallbackController(max_gpu_retries=2)
    calls: list[str] = []

    def failing_gpu():
        calls.append("gpu")
        raise RuntimeError("CUDA out of memory")

    def working_cpu():
        calls.append("cpu")
        return "cpu_ok"

    res, used_fb, reason = fc.run_with_fallback("llm", failing_gpu, working_cpu, allow_gpu=True)
    assert res == "cpu_ok"
    assert used_fb is True
    assert "CUDA out of memory" in (reason or "")

    # Second OOM exhausts retries -> trips circuit breaker
    res2, _, _ = fc.run_with_fallback("llm", failing_gpu, working_cpu, allow_gpu=True)
    assert res2 == "cpu_ok"
    assert fc.should_try_gpu("llm") is False

    # Subsequent calls skip failing GPU rather than retrying indefinitely
    calls.clear()
    res3, _, _ = fc.run_with_fallback("llm", failing_gpu, working_cpu, allow_gpu=True)
    assert res3 == "cpu_ok"
    assert calls == ["cpu"]


def test_cpu_only_mode_disables_gpu(isolated_settings: AppSettings) -> None:
    isolated_settings.execution_mode = "cpu_only"
    dm = DeviceManager(isolated_settings)
    plans = dm.build_execution_plans(model_size_mb=1000.0)
    assert plans["llm"].selected_device == "cpu"
    assert plans["llm"].gpu_layers == 0
    assert plans["embedding"].selected_device == "cpu"
    assert plans["reranker"].selected_device == "cpu"


def test_gpu_layer_estimation_partial_and_cpu_fallback() -> None:
    gm = GPUManager()
    small_gpu = GPUInfo(
        index=0,
        vendor="NVIDIA",
        name="RTX Test 4GB",
        total_vram_mb=4096,
        free_vram_mb=1800,
        cuda_compatible=True,
        vulkan_supported=True,
    )
    # 2500 MB model cannot fit completely in 1800 MB free VRAM -> partial offload, never blind max
    layers = gm.estimate_gpu_layers(model_size_mb=2500.0, context_window=4096, gpu=small_gpu, requested_layers=-1)
    assert 0 < layers < 99

    tiny_gpu = small_gpu.model_copy(update={"free_vram_mb": 300})
    assert gm.estimate_gpu_layers(model_size_mb=2500.0, context_window=4096, gpu=tiny_gpu) == 0


def test_cpu_manager_threads_and_context() -> None:
    cm = CPUManager()
    snap = HardwareSnapshot(
        os_name="Windows", os_version="11", architecture="AMD64", python_version="3.13",
        cpu_model="Test CPU", cpu_vendor="Intel", physical_cores=6, logical_cores=12,
        cpu_utilization_pct=10.0, total_ram_mb=8192, available_ram_mb=2200, ram_utilization_pct=70.0,
        storage_total_gb=100.0, storage_free_gb=50.0, model_storage_free_gb=50.0, detected_at="now",
    )
    assert cm.recommended_threads(snap, 0) == 6
    assert cm.recommended_context_window(snap, 8192, 1000.0) <= 2048

