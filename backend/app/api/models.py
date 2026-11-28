"""Local GGUF LLM, embedding, and reranker model inventory and lifecycle routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.utils.file_validation import FileValidationError, safe_resolve_under

router = APIRouter(prefix="/api/models", tags=["models"], dependencies=[Depends(require_auth)])


class LoadModelRequest(BaseModel):
    model_path: str


@router.get("")
def list_models(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    ggufs = container.llama_engine.model_manager.list_local_models(
        container.llama_engine.active_model_path
    )
    emb_dir = Path(container.settings.models_dir) / "embeddings"
    rr_dir = Path(container.settings.models_dir) / "reranker"
    local_embeddings = [p.name for p in emb_dir.iterdir() if p.is_dir()] if emb_dir.exists() else []
    local_rerankers = [p.name for p in rr_dir.iterdir() if p.is_dir()] if rr_dir.exists() else []
    return {
        "llm_models": [m.model_dump() for m in ggufs],
        "active_llm": {
            "model_name": container.llama_engine.active_model_name,
            "model_path": container.llama_engine.active_model_path,
            "status": container.llama_engine.status,
            "device": container.llama_engine.active_device,
            "backend": container.llama_engine.active_backend,
            "gpu_layers": container.llama_engine.active_gpu_layers,
            "context_window": container.llama_engine.active_context_window,
            "error": container.llama_engine.last_error,
        },
        "embedding": {
            "active_model": container.embedding_service.manager.model_id,
            "device": container.embedding_service.active_device,
            "backend": container.embedding_service.active_backend,
            "dimension": container.embedding_service.manager.dimension,
            "local_cached": local_embeddings,
        },
        "reranker": {
            "active_model": container.reranker.model_id,
            "enabled": container.settings.reranker_enabled,
            "device": container.reranker.active_device,
            "backend": container.reranker.active_backend,
            "local_cached": local_rerankers,
        },
    }


@router.post("/load")
def load_llm_model(
    req: LoadModelRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    target = Path(req.model_path)
    llm_dir = Path(container.settings.models_dir) / "llm"
    # Allow models inside models/llm/ or explicitly existing local .gguf files
    if not target.is_absolute():
        try:
            target = safe_resolve_under(llm_dir, req.model_path)
        except FileValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target.exists() or target.suffix.lower() != ".gguf":
        raise HTTPException(status_code=400, detail="Valid local .gguf model file is required.")

    container.settings.llm_model_path = str(target)
    container.db.set_config("llm_model_path", str(target))
    ok = container.llama_engine.load_model(str(target))
    container.persist_hardware_profile()
    if not ok:
        raise HTTPException(
            status_code=500,
            detail=container.llama_engine.last_error or "Failed to load selected GGUF model.",
        )
    return {
        "loaded": True,
        "model_name": container.llama_engine.active_model_name,
        "device": container.llama_engine.active_device,
        "backend": container.llama_engine.active_backend,
        "gpu_layers": container.llama_engine.active_gpu_layers,
        "status": container.llama_engine.status,
    }


@router.post("/unload")
def unload_llm_model(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    container.llama_engine.unload()
    return {"unloaded": True, "status": container.llama_engine.status}


@router.post("/reload-all")
def reload_all_models(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    container.restart_model_services()
    return {"reloaded": True, "telemetry": container.resource_monitor.get_dashboard_telemetry()}

