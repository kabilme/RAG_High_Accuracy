"""Hardware-aware device selector for embedding and reranking models."""

from __future__ import annotations

import logging

from backend.app.hardware.device_manager import DeviceManager

logger = logging.getLogger(__name__)


class ModelDeviceSelector:
    """Selects and verifies execution devices for PyTorch and ONNX Runtime models."""

    def __init__(self, device_manager: DeviceManager) -> None:
        self.device_manager = device_manager

    def select_device(self, component: str) -> tuple[str, str]:
        """Return (device_string, backend_name) for 'embedding' or 'reranker'."""
        plans = self.device_manager.plans or self.device_manager.build_execution_plans()
        plan = plans.get(component)
        if plan is None:
            return "cpu", "pytorch-cpu"
        return plan.selected_device, plan.backend

    @staticmethod
    def verify_dml_session(onnx_path: str) -> bool:
        """Verify that ONNX Runtime DirectML can create a session on this system."""
        try:
            import onnxruntime as ort

            if "DmlExecutionProvider" not in ort.get_available_providers():
                return False
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                onnx_path,
                sess_options=opts,
                providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            )
            return "DmlExecutionProvider" in sess.get_providers()
        except Exception as exc:
            logger.warning("DirectML session verification failed: %s", exc)
            return False

