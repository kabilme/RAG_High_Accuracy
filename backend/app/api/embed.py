"""Public embeddable chat API returning zero technical internals (only Online/Offline & chat text)."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from backend.app.api.deps import get_container
from backend.app.container import AppContainer
from backend.app.database.schemas import ChatRequest
from backend.app.llm.prompt_templates import INSUFFICIENT_EVIDENCE_RESPONSE
from backend.app.utils.helpers import new_id

router = APIRouter(prefix="/api/embed", tags=["embed"])

# Strip internal citation markers & diagnostic Reason lines for clean external chat output
_INLINE_SOURCE_RE = re.compile(r"\s*\[Source:[^\]]+\]", re.IGNORECASE)
_REASON_LINE_RE = re.compile(r"\n+Reason:\s*.*$", re.DOTALL)


class EmbedChatRequest(BaseModel):
    conversation_id: str | None = None
    query: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] | None = None


def _sanitize_embed_text(text: str) -> str:
    cleaned = _REASON_LINE_RE.sub("", text)
    cleaned = _INLINE_SOURCE_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned or INSUFFICIENT_EVIDENCE_RESPONSE


def _is_chat_online(container: AppContainer) -> bool:
    return bool(container.db.health_check() and container.llama_engine.is_ready())


@router.get("/status")
def embed_status(container: AppContainer = Depends(get_container)) -> dict[str, bool]:
    """Expose strictly whether the chat assistant is online or offline."""
    return {"online": _is_chat_online(container)}


@router.post("/ask")
def embed_ask(
    req: EmbedChatRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not _is_chat_online(container):
        return {
            "online": False,
            "conversation_id": req.conversation_id,
            "message": {
                "role": "assistant",
                "content": "Chat is currently offline. Please try again later.",
            },
        }

    try:
        chat_req = ChatRequest(
            conversation_id=req.conversation_id,
            query=req.query,
            document_ids=req.document_ids,
            stream=False,
            include_inspection=False,
        )
        conv_id, msg = container.chat_service.ask(chat_req)
        return {
            "online": True,
            "conversation_id": conv_id,
            "message": {
                "message_id": msg.message_id,
                "role": "assistant",
                "content": _sanitize_embed_text(msg.content),
                "created_at": msg.created_at,
            },
        }
    except Exception:
        return {
            "online": _is_chat_online(container),
            "conversation_id": req.conversation_id,
            "message": {
                "role": "assistant",
                "content": "Unable to process your request right now. Please try again.",
            },
        }


@router.post("/stream")
async def embed_stream(
    req: EmbedChatRequest,
    container: AppContainer = Depends(get_container),
):
    stream_id = new_id("emb")

    async def event_generator():
        if not _is_chat_online(container):
            offline_msg = "Chat is currently offline. Please try again later."
            yield {
                "event": "meta",
                "data": json.dumps({"type": "meta", "online": False, "stream_id": stream_id}),
            }
            yield {
                "event": "final",
                "data": json.dumps({"type": "final", "online": False, "answer": offline_msg}),
            }
            return

        chat_req = ChatRequest(
            conversation_id=req.conversation_id,
            query=req.query,
            document_ids=req.document_ids,
            stream=True,
            include_inspection=False,
        )
        try:
            for ev in container.chat_service.stream_ask(chat_req, stream_id=stream_id):
                ev_type = ev.get("type")
                if ev_type == "meta":
                    yield {
                        "event": "meta",
                        "data": json.dumps(
                            {
                                "type": "meta",
                                "online": True,
                                "conversation_id": ev.get("conversation_id"),
                                "stream_id": stream_id,
                            }
                        ),
                    }
                elif ev_type == "token":
                    yield {
                        "event": "token",
                        "data": json.dumps({"type": "token", "token": ev.get("token", "")}, ensure_ascii=False),
                    }
                elif ev_type == "final":
                    yield {
                        "event": "final",
                        "data": json.dumps(
                            {
                                "type": "final",
                                "online": True,
                                "conversation_id": ev.get("conversation_id"),
                                "message_id": ev.get("message_id"),
                                "answer": _sanitize_embed_text(ev.get("answer", "")),
                            },
                            ensure_ascii=False,
                        ),
                    }
        except Exception:
            yield {
                "event": "error",
                "data": json.dumps({"type": "error", "error": "Unable to generate a response right now."}),
            }

    return EventSourceResponse(event_generator())


@router.post("/stop/{stream_id}")
def embed_stop(stream_id: str, container: AppContainer = Depends(get_container)) -> dict[str, bool]:
    cancelled = container.rag_pipeline.llama_engine.cancel_stream(stream_id)
    return {"cancelled": cancelled}

