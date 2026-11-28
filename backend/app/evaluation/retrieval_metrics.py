"""Deterministic information retrieval metrics: Recall@K, Precision@K, MRR, MAP, and NDCG."""

from __future__ import annotations

import math
import re
from typing import Any


def is_chunk_relevant(
    chunk: dict[str, Any],
    expected_document: str = "",
    expected_page_or_section: str = "",
    relevant_supporting_text: str = "",
) -> bool:
    """Determine binary relevance of a retrieved chunk against test case ground truth."""
    if not expected_document and not relevant_supporting_text:
        return False

    doc_match = True
    if expected_document:
        fname = str(chunk.get("filename", "")).lower()
        exp = expected_document.strip().lower()
        doc_match = (exp in fname) or (fname in exp)
    if not doc_match:
        return False

    text_low = str(chunk.get("text", "")).lower()
    section_low = str(chunk.get("section", "") or chunk.get("heading", "")).lower()
    page_str = str(chunk.get("page_number", ""))

    if expected_page_or_section:
        exp_ps = expected_page_or_section.strip().lower()
        ps_match = (exp_ps == page_str) or (exp_ps in section_low) or (exp_ps in text_low)
        if not ps_match and not relevant_supporting_text:
            return False

    if relevant_supporting_text:
        snippet_tokens = [
            t for t in re.findall(r"[a-z0-9]{3,}", relevant_supporting_text.lower())
        ]
        if snippet_tokens:
            hits = sum(1 for t in snippet_tokens if t in text_low)
            if hits / len(snippet_tokens) < 0.45:
                return False

    return True


def compute_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    expected_document: str = "",
    expected_page_or_section: str = "",
    relevant_supporting_text: str = "",
    k: int | None = None,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, MAP, and NDCG@K for one query."""
    if not retrieved_chunks:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}

    top_items = retrieved_chunks[:k] if k else retrieved_chunks
    relevances = [
        1 if is_chunk_relevant(c, expected_document, expected_page_or_section, relevant_supporting_text) else 0
        for c in top_items
    ]
    total_rel = sum(relevances)
    if total_rel == 0:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}

    recall_at_k = 1.0  # At least one ground-truth supporting chunk was retrieved in top K
    precision_at_k = total_rel / len(top_items)

    # MRR
    mrr = 0.0
    for idx, rel in enumerate(relevances, start=1):
        if rel == 1:
            mrr = 1.0 / idx
            break

    # MAP
    precisions_at_hits: list[float] = []
    hits_so_far = 0
    for idx, rel in enumerate(relevances, start=1):
        if rel == 1:
            hits_so_far += 1
            precisions_at_hits.append(hits_so_far / idx)
    map_score = sum(precisions_at_hits) / total_rel if precisions_at_hits else 0.0

    # NDCG
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(relevances, start=1))
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal, start=1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall_at_k": round(recall_at_k, 4),
        "precision_at_k": round(precision_at_k, 4),
        "mrr": round(mrr, 4),
        "map": round(map_score, 4),
        "ndcg": round(ndcg, 4),
    }

