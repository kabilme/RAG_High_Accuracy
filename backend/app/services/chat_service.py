"""Conversation management service handling multi-turn history and persistence."""

from __future__ import annotations

from typing import Any, Iterator

from backend.app.database.schemas import (
    ChatRequest,
    ConversationRecord,
    MessageRecord,
)
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.utils.helpers import new_id, utc_now_iso


class ChatService:
    """Manages isolated conversations, multi-turn retrieval, and verified message storage."""

    def __init__(self, db: SQLiteManager, pipeline: RAGPipeline) -> None:
        self.db = db
        self.pipeline = pipeline

    def list_conversations(self) -> list[ConversationRecord]:
        return self.db.list_conversations()

    def create_conversation(self, title: str = "New Conversation") -> ConversationRecord:
        return self.db.create_conversation(title=title)

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        return self.db.get_conversation_messages(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        return self.db.delete_conversation(conversation_id)

    def clear_conversation(self, conversation_id: str) -> None:
        self.db.clear_conversation_messages(conversation_id)

    def set_feedback(self, message_id: str, feedback: int) -> bool:
        return self.db.set_message_feedback(message_id, feedback)

    def _prepare_history(self, conversation_id: str) -> list[dict[str, str]]:
        msgs = self.db.get_conversation_messages(conversation_id)
        return [{"role": m.role, "content": m.content} for m in msgs[-6:]]

    def ask(self, req: ChatRequest) -> tuple[str, MessageRecord]:
        conv_id = req.conversation_id
        if not conv_id or not self.db.get_conversation(conv_id):
            conv = self.db.create_conversation(title=req.query[:60])
            conv_id = conv.conversation_id
        else:
            existing_msgs = self.db.get_conversation_messages(conv_id)
            if not existing_msgs:
                self.db.update_conversation_title(conv_id, req.query[:60])

        history = self._prepare_history(conv_id)

        user_msg = MessageRecord(
            message_id=new_id("msg"),
            conversation_id=conv_id,
            role="user",
            content=req.query,
            created_at=utc_now_iso(),
        )
        self.db.add_message(user_msg)

        rag_res = self.pipeline.run(
            query=req.query,
            conversation_history=history,
            document_ids=req.document_ids,
            file_types=req.file_types,
            top_k=req.top_k,
        )

        assistant_msg = MessageRecord(
            message_id=new_id("msg"),
            conversation_id=conv_id,
            role="assistant",
            content=rag_res.answer,
            created_at=utc_now_iso(),
            sources=rag_res.sources,
            inspection=rag_res.inspection if req.include_inspection else None,
            validation_summary={
                "faithfulness_score": rag_res.validation.faithfulness_score,
                "supported_claims": rag_res.validation.supported_claims,
                "total_claims": rag_res.validation.total_claims,
                "unsupported_claims": rag_res.validation.unsupported_claims,
                "ungrounded_numbers": rag_res.validation.ungrounded_numbers,
                "warning": rag_res.validation.warning,
                "insufficient_evidence": rag_res.insufficient_evidence,
                "generation_duration_ms": rag_res.generation_duration_ms,
                "total_duration_ms": rag_res.total_duration_ms,
                "model_used": rag_res.model_used,
                "warnings": rag_res.warnings,
            },
        )
        self.db.add_message(assistant_msg)
        return conv_id, assistant_msg

    def stream_ask(self, req: ChatRequest, stream_id: str) -> Iterator[dict[str, Any]]:
        conv_id = req.conversation_id
        if not conv_id or not self.db.get_conversation(conv_id):
            conv = self.db.create_conversation(title=req.query[:60])
            conv_id = conv.conversation_id
        else:
            existing_msgs = self.db.get_conversation_messages(conv_id)
            if not existing_msgs:
                self.db.update_conversation_title(conv_id, req.query[:60])

        history = self._prepare_history(conv_id)

        user_msg = MessageRecord(
            message_id=new_id("msg"),
            conversation_id=conv_id,
            role="user",
            content=req.query,
            created_at=utc_now_iso(),
        )
        self.db.add_message(user_msg)
        yield {"type": "meta", "conversation_id": conv_id, "stream_id": stream_id}

        final_payload: dict[str, Any] | None = None
        for ev in self.pipeline.stream_run(
            query=req.query,
            conversation_history=history,
            document_ids=req.document_ids,
            file_types=req.file_types,
            top_k=req.top_k,
            stream_id=stream_id,
        ):
            if ev["type"] == "final":
                final_payload = ev
            elif ev["type"] == "inspection" and not req.include_inspection:
                continue
            else:
                yield ev

        if final_payload is not None:
            from backend.app.database.schemas import CitationReference, RetrievalInspection

            sources = [CitationReference(**s) for s in final_payload["sources"]]
            insp = RetrievalInspection(**final_payload["inspection"]) if req.include_inspection else None
            assistant_msg = MessageRecord(
                message_id=new_id("msg"),
                conversation_id=conv_id,
                role="assistant",
                content=final_payload["answer"],
                created_at=utc_now_iso(),
                sources=sources,
                inspection=insp,
                validation_summary=final_payload["validation"],
            )
            self.db.add_message(assistant_msg)
            yield {
                **final_payload,
                "conversation_id": conv_id,
                "message_id": assistant_msg.message_id,
                "inspection": final_payload["inspection"] if req.include_inspection else None,
            }

