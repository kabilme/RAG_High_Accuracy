"""System health check and structured application logs API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.utils.logging_config import read_recent_logs

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health_check(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    sqlite_ok = container.db.health_check()
    vector_count = container.vector_store.count_vectors()
    bm25_count = container.bm25.count()
    return {
        "status": "ok" if sqlite_ok else "degraded",
        "sqlite": "ok" if sqlite_ok else "error",
        "vector_store": "ok",
        "vector_count": vector_count,
        "bm25_count": bm25_count,
        "execution_mode": container.settings.execution_mode,
        "llm_status": container.llama_engine.status,
        "llm_device": container.llama_engine.active_device,
        "embedding_device": container.embedding_service.active_device,
        "reranker_device": container.reranker.active_device,
    }


@router.get("/logs", dependencies=[Depends(require_auth)])
def get_logs(
    limit: int = Query(default=150, ge=1, le=1000),
    level: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    events = read_recent_logs(container.settings.logs_dir, limit=limit, level=level)
    return {"logs": events}

