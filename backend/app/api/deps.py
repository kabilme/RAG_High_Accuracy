"""FastAPI request dependencies including container access and optional token auth."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request, status

from backend.app.container import AppContainer


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    container: AppContainer = request.app.state.container
    if not container.settings.auth_enabled:
        return
    expected = container.settings.api_token
    if not expected:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing local API authentication token.",
        )

