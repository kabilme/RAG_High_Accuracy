"""End-to-end RAG pipeline orchestrating retrieval, context building, generation, and verification."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from backend.app.config import AppSettings
from backend.app.database.schemas import CitationReference, RetrievalInspection
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.llm.llama_engine import LlamaEngine
from backend.app.llm.prompt_templates import INSUFFICIENT_EVIDENCE_RESPONSE
from backend.app.rag.answer_generator import AnswerGenerator
from backend.app.rag.answer_validator import AnswerValidationResult, AnswerValidator
from backend.app.rag.citation_validator import CitationValidator
from backend.app.retrieval.context_builder import ContextBuilder
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.utils.helpers import deduplicate_repetitions


@dataclass
class RAGResponse:
    answer: str
    sources: list[CitationReference]
    inspection: RetrievalInspection
    validation: AnswerValidationResult
    generation_duration_ms: float
    total_duration_ms: float
    insufficient_evidence: bool = False
    model_used: str = ""
    warnings: list[str] = field(default_factory=list)


class RAGPipeline:
    """Executes all 6 anti-hallucination stages from hybrid retrieval to verified citations."""

    def __init__(
        self,
        settings: AppSettings,
        db: SQLiteManager,
        retriever: HybridRetriever,
        llama_engine: LlamaEngine,
    ) -> None:
        self.settings = settings
        self.db = db
        self.retriever = retriever
        self.llama_engine = llama_engine
        self.context_builder = ContextBuilder()
        self.answer_generator = AnswerGenerator(llama_engine)
        self.citation_validator = CitationValidator(db)
        self.answer_validator = AnswerValidator()

    def prepare_context(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        top_k: int | None = None,
    ) -> tuple[str, list[dict[str, Any]], RetrievalInspection, bool, str | None]:
        """Run Stages 1–3 (Hybrid Search, Reranking, Evidence Sufficiency, Context Packing)."""
        candidates, inspection = self.retriever.retrieve(
            query=query,
            conversation_history=conversation_history,
            document_ids=document_ids,
            file_types=file_types,
            top_k=top_k,
        )

        sufficiency = self.answer_validator.assess_evidence_sufficiency(
            query=query,
            candidates=candidates,
            reranker_enabled=self.settings.reranker_enabled,
        )
        inspection.evidence_sufficient = sufficiency.sufficient
        inspection.insufficiency_reason = sufficiency.reason

        if not sufficiency.sufficient:
            return "", [], inspection, False, sufficiency.reason

        # Reserve budget for system prompt, conversation turns, and generation tokens
        max_ctx_tokens = max(
            512,
            self.llama_engine.active_context_window - self.settings.max_tokens - 650,
        )
        ctx = self.context_builder.build(
            candidates=candidates,
            max_chunks=self.settings.max_context_chunks,
            max_context_tokens=max_ctx_tokens,
            token_counter=self.llama_engine.count_tokens,
        )
        selected_ids = {c["chunk_id"] for c in ctx.selected_chunks}
        for dbg in inspection.reranked_results:
            dbg.selected_for_context = dbg.chunk_id in selected_ids
        inspection.final_context_chunks = [
            dbg for dbg in inspection.reranked_results if dbg.selected_for_context
        ]
        inspection.conflict_detected = ctx.conflict_detected
        return ctx.formatted_context, ctx.selected_chunks, inspection, True, None

    def run(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        top_k: int | None = None,
    ) -> RAGResponse:
        t0 = time.perf_counter()
        formatted_ctx, selected_chunks, inspection, sufficient, reason = self.prepare_context(
            query=query,
            conversation_history=conversation_history,
            document_ids=document_ids,
            file_types=file_types,
            top_k=top_k,
        )

        t_gen = time.perf_counter()
        if not sufficient:
            raw_answer = INSUFFICIENT_EVIDENCE_RESPONSE
            if reason:
                raw_answer += f"\n\nReason: {reason}"
        else:
            raw_answer = self.answer_generator.generate(
                query=query,
                formatted_context=formatted_ctx,
                conversation_history=conversation_history,
            )
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        if sufficient:
            raw_answer = deduplicate_repetitions(raw_answer) or raw_answer

        cit_res = self.citation_validator.validate(raw_answer, selected_chunks)
        ans_val = self.answer_validator.validate_answer(query, cit_res.cleaned_answer, selected_chunks)

        warnings: list[str] = []
        if cit_res.removed_citations:
            warnings.append(f"Removed/adjusted {len(cit_res.removed_citations)} unverified citation(s).")
        if ans_val.warning:
            warnings.append(ans_val.warning)

        final_answer = cit_res.cleaned_answer
        final_sources = cit_res.citations if sufficient else []
        is_insufficient = not sufficient or ans_val.insufficient_evidence

        if ans_val.hallucination_blocked:
            final_answer = (
                f"{INSUFFICIENT_EVIDENCE_RESPONSE}\n\n"
                "Reason: The candidate answer contained claims or numbers not supported by the retrieved document evidence."
            )
            final_sources = []
            is_insufficient = True
            warnings.append("Blocked ungrounded answer during Stage 6 verification.")

        total_ms = (time.perf_counter() - t0) * 1000.0
        return RAGResponse(
            answer=final_answer,
            sources=final_sources,
            inspection=inspection,
            validation=ans_val,
            generation_duration_ms=round(gen_ms, 2),
            total_duration_ms=round(total_ms, 2),
            insufficient_evidence=is_insufficient,
            model_used=self.llama_engine.active_model_name or "not-loaded",
            warnings=warnings,
        )

    def stream_run(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        top_k: int | None = None,
        stream_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield structured events: inspection, token, final (validated answer + citations)."""
        t0 = time.perf_counter()
        formatted_ctx, selected_chunks, inspection, sufficient, reason = self.prepare_context(
            query=query,
            conversation_history=conversation_history,
            document_ids=document_ids,
            file_types=file_types,
            top_k=top_k,
        )
        yield {"type": "inspection", "inspection": inspection.model_dump()}

        t_gen = time.perf_counter()
        chunks_out: list[str] = []
        if not sufficient:
            msg = INSUFFICIENT_EVIDENCE_RESPONSE + (f"\n\nReason: {reason}" if reason else "")
            chunks_out.append(msg)
            yield {"type": "token", "token": msg}
        else:
            for tok in self.answer_generator.stream(
                query=query,
                formatted_context=formatted_ctx,
                conversation_history=conversation_history,
                stream_id=stream_id,
            ):
                chunks_out.append(tok)
                yield {"type": "token", "token": tok}

        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        raw_answer = "".join(chunks_out).strip() or INSUFFICIENT_EVIDENCE_RESPONSE
        if sufficient:
            raw_answer = deduplicate_repetitions(raw_answer) or raw_answer

        cit_res = self.citation_validator.validate(raw_answer, selected_chunks)
        ans_val = self.answer_validator.validate_answer(query, cit_res.cleaned_answer, selected_chunks)
        total_ms = (time.perf_counter() - t0) * 1000.0

        final_answer = cit_res.cleaned_answer
        final_sources = [s.model_dump() for s in (cit_res.citations if sufficient else [])]
        is_insufficient = not sufficient or ans_val.insufficient_evidence
        warning_msg = ans_val.warning

        if ans_val.hallucination_blocked:
            final_answer = (
                f"{INSUFFICIENT_EVIDENCE_RESPONSE}\n\n"
                "Reason: The candidate answer contained claims or numbers not supported by the retrieved document evidence."
            )
            final_sources = []
            is_insufficient = True
            warning_msg = (warning_msg + " Blocked ungrounded response." if warning_msg else "Blocked ungrounded response.")

        yield {
            "type": "final",
            "answer": final_answer,
            "sources": final_sources,
            "inspection": inspection.model_dump(),
            "validation": {
                "faithfulness_score": ans_val.faithfulness_score,
                "supported_claims": ans_val.supported_claims,
                "total_claims": ans_val.total_claims,
                "unsupported_claims": ans_val.unsupported_claims,
                "ungrounded_numbers": ans_val.ungrounded_numbers,
                "removed_citations": cit_res.removed_citations,
                "warning": warning_msg,
                "insufficient_evidence": is_insufficient,
                "generation_duration_ms": round(gen_ms, 2),
                "total_duration_ms": round(total_ms, 2),
                "model_used": self.llama_engine.active_model_name or "not-loaded",
            },
        }

