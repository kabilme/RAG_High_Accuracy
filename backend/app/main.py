"""FastAPI entrypoint wiring lifespan initialization, routers, embed support, and static serving."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api import (
    chat,
    documents,
    embed,
    evaluation,
    hardware,
    logs,
    models,
    settings as settings_api,
)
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

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = AppContainer(cfg)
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

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def embed_cors_and_frame_headers(request: Request, call_next):
        path = request.url.path
        is_embed_route = (
            path.startswith("/api/embed")
            or path == "/embed"
            or path == "/embed-widget.js"
        )
        if is_embed_route and request.method == "OPTIONS":
            origin = request.headers.get("origin") or "*"
            allow_origin = "*" if "*" in cfg.embed_allowed_origins else (
                origin if origin in cfg.embed_allowed_origins else cfg.embed_allowed_origins[0]
            )
            return Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Origin": allow_origin,
                    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type",
                },
            )

        response = await call_next(request)
        if is_embed_route:
            origin = request.headers.get("origin") or "*"
            if "*" in cfg.embed_allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = "*"
            elif origin in cfg.embed_allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = origin
            # Permit embedding inside external iframes
            if "x-frame-options" in response.headers:
                del response.headers["x-frame-options"]
        return response

    app.include_router(logs.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(embed.router)
    app.include_router(hardware.router)
    app.include_router(models.router)
    app.include_router(settings_api.router)
    app.include_router(evaluation.router)

    root = get_project_root()
    dist_dir = root / "frontend" / "dist"
    public_dir = root / "frontend" / "public"

    @app.get("/embed-widget.js", include_in_schema=False)
    def serve_embed_script():
        for candidate in (dist_dir / "embed-widget.js", public_dir / "embed-widget.js"):
            if candidate.exists():
                return FileResponse(str(candidate), media_type="application/javascript")
        return Response(content="console.error('Embed widget script not found');", media_type="application/javascript", status_code=404)

    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root():
            return FileResponse(str(dist_dir / "index.html"))

        @app.get("/embed", include_in_schema=False)
        def serve_embed_page():
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
