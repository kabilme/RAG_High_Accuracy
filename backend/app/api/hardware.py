"""Hardware inspection, execution mode switching, and safe model service restarts."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.database.schemas import ExecutionModeRequest

router = APIRouter(prefix="/api/hardware", tags=["hardware"], dependencies=[Depends(require_auth)])


@router.get("/status")
def get_hardware_status(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    telemetry = container.resource_monitor.get_dashboard_telemetry()
    plans = container.device_manager.plans or container.device_manager.build_execution_plans()
    profile = container.db.get_latest_hardware_profile()
    return {
        "snapshot": container.device_manager.snapshot.model_dump(),
        "plans": {k: v.model_dump() for k, v in plans.items()},
        "telemetry": telemetry,
        "saved_profile": profile.model_dump() if profile else None,
    }


@router.post("/refresh")
def refresh_hardware(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    snap = container.device_manager.refresh_hardware()
    plans = container.device_manager.build_execution_plans()
    profile = container.persist_hardware_profile(snap)
    return {
        "snapshot": snap.model_dump(),
        "plans": {k: v.model_dump() for k, v in plans.items()},
        "saved_profile": profile.model_dump(),
    }


@router.post("/mode")
def switch_execution_mode(
    req: ExecutionModeRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    container.settings.execution_mode = req.execution_mode
    container.db.set_config("execution_mode", req.execution_mode)

    if req.gpu_layers is not None:
        container.settings.gpu_layers = req.gpu_layers
        container.db.set_config("gpu_layers", req.gpu_layers)
    if req.cpu_threads is not None:
        container.settings.cpu_threads = req.cpu_threads
        container.db.set_config("cpu_threads", req.cpu_threads)

    if req.execution_mode != "cpu_only":
        container.device_manager.fallback_controller.reset()

    if req.restart_services:
        container.restart_model_services()
    else:
        container.device_manager.build_execution_plans()

    return {
        "execution_mode": container.settings.execution_mode,
        "plans": {k: v.model_dump() for k, v in container.device_manager.plans.items()},
        "telemetry": container.resource_monitor.get_dashboard_telemetry(),
    }

