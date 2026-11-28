"""FastAPI entrypoint wiring lifespan initialization, routers, and local static serving."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import chat, documents, evaluation, hardware, logs, models, settings as settings_api
from backend.app.config import AppSettings, get_project_root
from backend.app.container import AppContainer

logger = logging.getLogger(__name__)


def create_app(
    app_settings: AppSettings | None = None,
    load_models_on_startup: bool | None = None,
) -> FastAPI:
    cfg = app_settings or AppSettings()
    if load_models_on_startup is None:
        load_models_on_startup = os.environ.get("RAG_SKIP_STARTUP_MODELS", "0") != "1"

    container = AppContainer(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container
        container.startup(load_models=load_models_on_startup)
        logger.info("%s backend started at http://%s:%d", cfg.app_name, cfg.host, cfg.port)
        try:
            yield
        finally:
            container.shutdown()
            logger.info("%s backend shut down cleanly.", cfg.app_name)

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description="High-Accuracy Local RAG System with Automatic GPU/CPU Detection",
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(logs.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(hardware.router)
    app.include_router(models.router)
    app.include_router(settings_api.router)
    app.include_router(evaluation.router)

    # Optionally serve built React Vite SPA when frontend/dist exists
    dist_dir = get_project_root() / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root():
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()

