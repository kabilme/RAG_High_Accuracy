"""Hybrid retrieval combining dense search, BM25, Reciprocal Rank Fusion, and parent expansion."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.app.config import AppSettings
from backend.app.database.schemas import RetrievalInspection, RetrievedChunkDebug
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.dense_retriever import DenseRetriever
from backend.app.retrieval.query_processor import QueryProcessor
from backend.app.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Executes multi-query dense + BM25 search, RRF fusion, parent expansion, and reranking."""

    def __init__(
        self,
        settings: AppSettings,
        db: SQLiteManager,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker,
    ) -> None:
        self.settings = settings
        self.db = db
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.reranker = reranker
        self.query_processor = QueryProcessor(known_vocabulary=bm25_retriever.vocabulary)

    def refresh_vocabulary(self) -> None:
        self.query_processor.update_vocabulary(self.bm25.vocabulary)

    def retrieve(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        top_k: int | None = None,
    ) -> tuple[list[dict[str, Any]], RetrievalInspection]:
        t0 = time.perf_counter()
        self.refresh_vocabulary()
        processed = self.query_processor.process(query, conversation_history)

        dense_k = self.settings.dense_top_k
        bm25_k = self.settings.bm25_top_k
        rrf_k = self.settings.rrf_k

        # Retrieve per subquestion/query variant to preserve evidence coverage
        queries_to_run = processed.expanded_queries or [processed.resolved_query]
        dense_best: dict[str, tuple[int, float]] = {}
        bm25_best: dict[str, tuple[int, float]] = {}

        rrf_scores: dict[str, float] = {}

        for q_idx, q_variant in enumerate(queries_to_run):
            weight_mult = 1.0 if q_idx == 0 else 0.75
            d_hits = self.dense.retrieve(
                q_variant,
                top_k=dense_k,
                document_ids=document_ids,
                file_types=file_types,
            )
            b_hits = self.bm25.search(
                q_variant,
                top_k=bm25_k,
                document_ids=document_ids,
                file_types=file_types,
            )

            for rank, hit in enumerate(d_hits, start=1):
                cid = hit["chunk_id"]
                score = float(hit["score"])
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                    weight_mult * self.settings.dense_weight / (rrf_k + rank)
                )
                prev = dense_best.get(cid)
                if prev is None or score > prev[1]:
                    dense_best[cid] = (rank, score)

            for rank, hit in enumerate(b_hits, start=1):
                cid = hit["chunk_id"]
                score = float(hit["score"])
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                    weight_mult * self.settings.bm25_weight / (rrf_k + rank)
                )
                prev = bm25_best.get(cid)
                if prev is None or score > prev[1]:
                    bm25_best[cid] = (rank, score)

        # Rank fused child candidates
        fused_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        pool_limit = max(self.settings.rerank_top_k * 3, 24)
        top_child_ids = fused_ids[:pool_limit]

        child_map = self.db.get_chunks_by_ids(top_child_ids)
        parent_ids = [
            ch.parent_chunk_id for ch in child_map.values() if ch.parent_chunk_id
        ]
        parent_map = self.db.get_chunks_by_ids(list(set(parent_ids)))

        # Build parent-expanded deduplicated candidate list for cross-encoder reranking
        candidates_by_key: dict[str, dict[str, Any]] = {}
        for cid in top_child_ids:
            child = child_map.get(cid)
            if child is None:
                continue
            parent = parent_map.get(child.parent_chunk_id) if child.parent_chunk_id else None
            context_chunk = parent if parent is not None else child
            dedup_key = context_chunk.chunk_id

            d_info = dense_best.get(cid)
            b_info = bm25_best.get(cid)
            candidate = {
                "chunk_id": child.chunk_id,
                "parent_chunk_id": child.parent_chunk_id,
                "context_chunk_id": context_chunk.chunk_id,
                "document_id": context_chunk.document_id,
                "filename": context_chunk.source_filename,
                "page_number": child.page_number,
                "page_end": context_chunk.page_end,
                "heading": context_chunk.heading,
                "section": context_chunk.section,
                "sequence_number": context_chunk.sequence_number,
                "text": context_chunk.chunk_text,
                "matched_child_text": child.chunk_text,
                "dense_rank": d_info[0] if d_info else None,
                "dense_score": round(d_info[1], 4) if d_info else None,
                "bm25_rank": b_info[0] if b_info else None,
                "bm25_score": round(b_info[1], 4) if b_info else None,
                "rrf_score": round(rrf_scores[cid], 6),
                "rerank_score": None,
            }
            existing = candidates_by_key.get(dedup_key)
            if existing is None or candidate["rrf_score"] > existing["rrf_score"]:
                candidates_by_key[dedup_key] = candidate

        rrf_candidates = sorted(
            candidates_by_key.values(), key=lambda x: x["rrf_score"], reverse=True
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        t_rerank = time.perf_counter()
        rerank_limit = top_k or self.settings.rerank_top_k
        reranked = self.reranker.rerank(
            processed.resolved_query,
            rrf_candidates[: max(rerank_limit * 2, 16)],
            top_k=rerank_limit,
        )
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        # Build debug lists for retrieval inspection UI
        def to_debug(items: list[dict[str, Any]], selected_ids: set[str] | None = None) -> list[RetrievedChunkDebug]:
            out: list[RetrievedChunkDebug] = []
            for it in items:
                out.append(
                    RetrievedChunkDebug(
                        chunk_id=it["chunk_id"],
                        parent_chunk_id=it.get("parent_chunk_id"),
                        document_id=it["document_id"],
                        filename=it["filename"],
                        page_number=it["page_number"],
                        section=it.get("section", ""),
                        heading=it.get("heading", ""),
                        text=it["text"][:1000],
                        dense_score=it.get("dense_score"),
                        dense_rank=it.get("dense_rank"),
                        bm25_score=it.get("bm25_score"),
                        bm25_rank=it.get("bm25_rank"),
                        rrf_score=it.get("rrf_score", 0.0),
                        rerank_score=it.get("rerank_score"),
                        selected_for_context=bool(selected_ids and it["chunk_id"] in selected_ids),
                    )
                )
            return out

        dense_only = sorted(
            [c for c in rrf_candidates if c["dense_rank"] is not None],
            key=lambda x: x["dense_rank"],
        )[:10]
        bm25_only = sorted(
            [c for c in rrf_candidates if c["bm25_rank"] is not None],
            key=lambda x: x["bm25_rank"],
        )[:10]

        inspection = RetrievalInspection(
            original_query=processed.original_query,
            processed_query=processed.resolved_query,
            rewritten_queries=processed.expanded_queries,
            subquestions=processed.subquestions,
            keywords=processed.keywords,
            dense_results=to_debug(dense_only),
            bm25_results=to_debug(bm25_only),
            rrf_results=to_debug(rrf_candidates[:12]),
            reranked_results=to_debug(reranked),
            retrieval_duration_ms=round(retrieval_ms, 2),
            rerank_duration_ms=round(rerank_ms, 2),
        )
        return reranked, inspection

