"""Generation quality, citation accuracy, faithfulness, and hallucination checks."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.llm.prompt_templates import INSUFFICIENT_EVIDENCE_RESPONSE
from backend.app.rag.rag_pipeline import RAGResponse
from backend.app.retrieval.query_processor import STOPWORDS


def _content_tokens(text: str) -> list[str]:
    return [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", text)
        if len(t) >= 2 and t.lower() not in STOPWORDS
    ]


def _token_f1(pred: str, ref: str) -> float:
    p_toks = _content_tokens(pred)
    r_toks = _content_tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    p_set = set(p_toks)
    r_set = set(r_toks)
    overlap = len(p_set & r_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_set)
    rec = overlap / len(r_set)
    return round(2 * prec * rec / (prec + rec), 4)


def compute_generation_metrics(
    question: str,
    expected_answer: str,
    expected_document: str,
    relevant_supporting_text: str,
    expect_insufficient_evidence: bool,
    rag_response: RAGResponse,
    embedding_service: EmbeddingService | None = None,
) -> dict[str, Any]:
    """Evaluate answer correctness, relevance, faithfulness, citations, coverage, and hallucination."""
    ans = rag_response.answer.strip()
    refused = INSUFFICIENT_EVIDENCE_RESPONSE.lower() in ans.lower() or rag_response.insufficient_evidence

    if expect_insufficient_evidence:
        handled_properly = refused
        return {
            "answer_correctness": 1.0 if handled_properly else 0.0,
            "answer_relevance": 1.0 if handled_properly else 0.2,
            "faithfulness": 1.0 if handled_properly else 0.0,
            "citation_accuracy": 1.0 if handled_properly else 0.0,
            "evidence_coverage": 1.0 if handled_properly else 0.0,
            "hallucination_detected": not handled_properly,
            "insufficient_evidence_handled": handled_properly,
        }

    if refused:
        return {
            "answer_correctness": 0.0,
            "answer_relevance": 0.2,
            "faithfulness": 1.0,
            "citation_accuracy": 0.0,
            "evidence_coverage": 0.0,
            "hallucination_detected": False,
            "insufficient_evidence_handled": False,
        }

    # Answer correctness: combine lexical F1, numeric matching, and local semantic cosine similarity
    lex_f1 = _token_f1(ans, expected_answer) if expected_answer else 0.0
    sem_sim = lex_f1
    if embedding_service and expected_answer:
        try:
            vecs = embedding_service.embed_documents([ans[:1500], expected_answer[:1500]])
            if len(vecs) == 2:
                sem_sim = float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))
        except Exception:
            sem_sim = lex_f1

    # Numeric recall against expected answer
    exp_nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", expected_answer)
    num_bonus = 1.0
    if exp_nums:
        num_bonus = sum(1 for n in exp_nums if n in ans) / len(exp_nums)

    correctness = round(
        (0.45 * sem_sim + 0.35 * lex_f1 + 0.20 * num_bonus) if expected_answer else rag_response.validation.faithfulness_score,
        4,
    )

    # Answer relevance to question
    q_toks = set(_content_tokens(question))
    a_toks = set(_content_tokens(ans))
    lex_rel = len(q_toks & a_toks) / max(len(q_toks), 1)
    sem_rel = lex_rel
    if embedding_service:
        try:
            q_vec = embedding_service.embed_query(question)
            a_vec = embedding_service.embed_documents([ans[:1200]])[0]
            sem_rel = float(np.clip(np.dot(q_vec, a_vec), 0.0, 1.0))
        except Exception:
            sem_rel = lex_rel
    relevance = round(max(lex_rel, sem_rel), 4)

    # Citation accuracy: verified citations matching expected document
    citations = rag_response.sources
    if not citations:
        cit_acc = 0.0
    else:
        verified_ratio = sum(1 for c in citations if c.verified) / len(citations)
        if expected_document:
            doc_hit = any(expected_document.lower() in c.filename.lower() for c in citations)
            cit_acc = round(verified_ratio * (1.0 if doc_hit else 0.3), 4)
        else:
            cit_acc = round(verified_ratio, 4)

    # Evidence coverage against relevant_supporting_text or expected_answer
    target_ev = relevant_supporting_text or expected_answer
    ev_toks = set(_content_tokens(target_ev))
    coverage = round(len(ev_toks & a_toks) / max(len(ev_toks), 1), 4) if ev_toks else 1.0

    faithfulness = rag_response.validation.faithfulness_score
    hallucination_detected = bool(
        rag_response.validation.ungrounded_numbers
        or faithfulness < 0.55
        or not citations
    )

    return {
        "answer_correctness": correctness,
        "answer_relevance": relevance,
        "faithfulness": faithfulness,
        "citation_accuracy": cit_acc,
        "evidence_coverage": coverage,
        "hallucination_detected": hallucination_detected,
        "insufficient_evidence_handled": True,
    }

