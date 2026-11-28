"""Chat, SSE streaming, cancellation, conversation lifecycle, and feedback API routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.database.schemas import ChatRequest, FeedbackRequest
from backend.app.utils.helpers import new_id

router = APIRouter(prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_auth)])


@router.get("/conversations")
def list_conversations(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    convs = container.chat_service.list_conversations()
    return {"conversations": [c.model_dump() for c in convs]}


@router.post("/conversations")
def create_conversation(
    title: str = "New Conversation",
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    conv = container.chat_service.create_conversation(title=title)
    return {"conversation": conv.model_dump()}


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    conv = container.db.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = container.chat_service.get_messages(conversation_id)
    return {
        "conversation": conv.model_dump(),
        "messages": [m.model_dump() for m in msgs],
    }


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not container.chat_service.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@router.post("/conversations/{conversation_id}/clear")
def clear_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not container.db.get_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    container.chat_service.clear_conversation(conversation_id)
    return {"cleared": True, "conversation_id": conversation_id}


@router.post("/ask")
def ask_question(
    req: ChatRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    try:
        conv_id, msg = container.chat_service.ask(req)
        return {"conversation_id": conv_id, "message": msg.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc


@router.post("/stream")
async def stream_question(
    req: ChatRequest,
    container: AppContainer = Depends(get_container),
):
    stream_id = new_id("stream")

    async def event_generator():
        try:
            for ev in container.chat_service.stream_ask(req, stream_id=stream_id):
                yield {
                    "event": ev["type"],
                    "data": json.dumps(ev, ensure_ascii=False),
                }
        except Exception as exc:
            yield {
                "event": "error",
                "data": json.dumps({"type": "error", "error": str(exc)}),
            }

    return EventSourceResponse(event_generator())


@router.post("/stop/{stream_id}")
def stop_generation(stream_id: str, container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    cancelled = container.rag_pipeline.llama_engine.cancel_stream(stream_id)
    return {"stream_id": stream_id, "cancelled": cancelled}


@router.post("/messages/{message_id}/feedback")
def submit_feedback(
    message_id: str,
    req: FeedbackRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not container.chat_service.set_feedback(message_id, req.feedback):
        raise HTTPException(status_code=404, detail="Message not found.")
    return {"message_id": message_id, "feedback": req.feedback}

