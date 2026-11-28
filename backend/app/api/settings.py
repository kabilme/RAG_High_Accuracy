"""Validated application settings endpoint with safe model & re-indexing coordination."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.database.schemas import SettingsUpdateRequest
from backend.app.utils.logging_config import setup_logging

router = APIRouter(prefix="/api/settings", tags=["settings"], dependencies=[Depends(require_auth)])


@router.get("")
def get_settings(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    data = container.settings.model_dump()
    # Never expose configured API token back over GET
    if data.get("api_token"):
        data["api_token"] = "***"
    return {"settings": data}


@router.put("")
def update_settings(
    req: SettingsUpdateRequest,
    reindex_on_embedding_change: bool = Query(default=True),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    updates = req.model_dump(exclude_none=True)
    if not updates:
        return {"settings": container.settings.model_dump(), "reindexed": False}

    prev_embedding = container.settings.embedding_model
    prev_reranker = container.settings.reranker_model
    prev_reranker_enabled = container.settings.reranker_enabled
    prev_mode = container.settings.execution_mode
    prev_llm = container.settings.llm_model_path
    prev_emb_dev = container.settings.embedding_device
    prev_rr_dev = container.settings.reranker_device

    # Validate full settings model together (cross-field checks like overlap < chunk_size)
    try:
        candidate = container.settings.model_copy(update=updates)
        type(container.settings).model_validate(candidate.model_dump())
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    for key, val in updates.items():
        setattr(container.settings, key, val)
        container.db.set_config(key, val)

    container.settings.ensure_directories()
    if "log_level" in updates:
        setup_logging(container.settings.logs_dir, container.settings.log_level)

    reindexed_info = None
    embedding_changed = (
        "embedding_model" in updates and updates["embedding_model"] != prev_embedding
    )

    if embedding_changed and reindex_on_embedding_change:
        reindexed_info = container.document_service.reindex_all(updates["embedding_model"])
    elif (
        embedding_changed
        or ("embedding_device" in updates and updates["embedding_device"] != prev_emb_dev)
        or ("execution_mode" in updates and updates["execution_mode"] != prev_mode)
    ):
        container.device_manager.build_execution_plans()
        container.embedding_service.reload(container.settings.embedding_model)

    if (
        ("reranker_model" in updates and updates["reranker_model"] != prev_reranker)
        or ("reranker_enabled" in updates and updates["reranker_enabled"] != prev_reranker_enabled)
        or ("reranker_device" in updates and updates["reranker_device"] != prev_rr_dev)
        or ("execution_mode" in updates and updates["execution_mode"] != prev_mode)
    ):
        container.device_manager.build_execution_plans()
        container.reranker.reload(container.settings.reranker_model)

    llm_fields = {
        "llm_model_path", "execution_mode", "llm_backend", "cpu_threads",
        "gpu_layers", "context_window", "batch_size",
    }
    if any(k in updates for k in llm_fields):
        if container.settings.execution_mode != "cpu_only":
            container.device_manager.fallback_controller.reset("llm")
        if ("llm_model_path" in updates and updates["llm_model_path"] != prev_llm) or (
            "execution_mode" in updates and updates["execution_mode"] != prev_mode
        ) or any(k in updates for k in {"cpu_threads", "gpu_layers", "context_window", "batch_size", "llm_backend"}):
            container.llama_engine.load_model(container.settings.llm_model_path or None)

    container.persist_hardware_profile()
    return {
        "settings": container.settings.model_dump(exclude={"api_token"}),
        "reindexed": bool(reindexed_info),
        "reindex_summary": reindexed_info,
    }

