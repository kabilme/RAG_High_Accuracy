"""Hardware fallback controller with failure circuit-breaker for per-component recovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from backend.app.hardware.gpu_manager import GPUManager

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class FallbackState:
    component: str
    gpu_attempts: int = 0
    gpu_disabled: bool = False
    last_error: str | None = None
    fallback_events: list[str] = field(default_factory=list)


class FallbackController:
    """Executes GPU initialization with partial-offload reduction and automatic CPU fallback.

    Prevents infinite retries of an incompatible GPU configuration via circuit-breaking.
    """

    def __init__(self, max_gpu_retries: int = 2) -> None:
        self.max_gpu_retries = max_gpu_retries
        self._states: dict[str, FallbackState] = {
            "llm": FallbackState("llm"),
            "embedding": FallbackState("embedding"),
            "reranker": FallbackState("reranker"),
        }

    def get_state(self, component: str) -> FallbackState:
        if component not in self._states:
            self._states[component] = FallbackState(component)
        return self._states[component]

    def reset(self, component: str | None = None) -> None:
        if component:
            self._states[component] = FallbackState(component)
        else:
            for k in list(self._states.keys()):
                self._states[k] = FallbackState(k)

    def should_try_gpu(self, component: str) -> bool:
        state = self.get_state(component)
        return not state.gpu_disabled and state.gpu_attempts < self.max_gpu_retries

    def record_gpu_failure(self, component: str, error: Exception | str) -> None:
        state = self.get_state(component)
        state.gpu_attempts += 1
        err_text = str(error)
        state.last_error = err_text
        state.fallback_events.append(err_text)
        if state.gpu_attempts >= self.max_gpu_retries or not GPUManager.is_oom_error(err_text):
            # Incompatible driver/backend or repeated OOM: trip circuit breaker to CPU
            state.gpu_disabled = True
        logger.warning(
            "GPU failure on component '%s' (attempt %d/%d, disabled=%s): %s",
            component,
            state.gpu_attempts,
            self.max_gpu_retries,
            state.gpu_disabled,
            err_text,
            extra={"component": component, "gpu_disabled": state.gpu_disabled},
        )

    def run_with_fallback(
        self,
        component: str,
        gpu_fn: Callable[[], T],
        cpu_fn: Callable[[], T],
        allow_gpu: bool = True,
    ) -> tuple[T, bool, str | None]:
        """Try gpu_fn when permitted; automatically fall back to cpu_fn on failure.

        Returns:
            Tuple of (result, used_cpu_fallback, fallback_reason)
        """
        if allow_gpu and self.should_try_gpu(component):
            try:
                result = gpu_fn()
                return result, False, None
            except Exception as exc:
                self.record_gpu_failure(component, exc)
                reason = f"GPU initialization/execution failed ({exc}); fell back to CPU."
                logger.warning("%s fallback triggered: %s", component, reason)
                cpu_res = cpu_fn()
                return cpu_res, True, reason

        reason = self.get_state(component).last_error
        return cpu_fn(), bool(allow_gpu and reason), reason

    def summary(self) -> dict[str, dict[str, object]]:
        return {
            name: {
                "gpu_attempts": s.gpu_attempts,
                "gpu_disabled": s.gpu_disabled,
                "last_error": s.last_error,
                "fallback_events": s.fallback_events[-10:],
            }
            for name, s in self._states.items()
        }

