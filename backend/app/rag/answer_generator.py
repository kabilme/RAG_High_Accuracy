"""Grounded answer generation wrapping local LlamaEngine and streaming cancellation."""

from __future__ import annotations

from typing import Iterator

from backend.app.llm.llama_engine import LlamaEngine
from backend.app.llm.prompt_templates import (
    INSUFFICIENT_EVIDENCE_RESPONSE,
    build_rag_messages,
)


class AnswerGenerator:
    """Generates strictly document-grounded answers using the local GGUF LLM."""

    def __init__(self, llama_engine: LlamaEngine) -> None:
        self.llama_engine = llama_engine

    def generate(
        self,
        query: str,
        formatted_context: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> str:
        if not formatted_context.strip():
            return INSUFFICIENT_EVIDENCE_RESPONSE
        messages = build_rag_messages(query, formatted_context, conversation_history)
        return self.llama_engine.generate(messages)

    def stream(
        self,
        query: str,
        formatted_context: str,
        conversation_history: list[dict[str, str]] | None = None,
        stream_id: str | None = None,
    ) -> Iterator[str]:
        if not formatted_context.strip():
            yield INSUFFICIENT_EVIDENCE_RESPONSE
            return
        messages = build_rag_messages(query, formatted_context, conversation_history)
        yield from self.llama_engine.stream_generate(messages, stream_id=stream_id)

