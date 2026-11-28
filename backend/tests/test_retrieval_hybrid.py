"""Tests for query processing, BM25, Qdrant dense search, RRF fusion, and cross-encoder reranking."""

from __future__ import annotations

from pathlib import Path

from backend.app.container import AppContainer
from backend.app.retrieval.query_processor import QueryProcessor


def test_query_processor_followup_and_subquestions() -> None:
    vocab = {
        "wireguard", "employee", "allowance", "handbook", "leave", "annual", "calendar",
        "requirement", "security", "incident", "response", "department", "policy",
        "hardware", "remote", "access", "certificate", "medical", "alerts", "system",
    }
    qp = QueryProcessor(known_vocabulary=vocab)
    pq = qp.process(
        "What is the leave allowence and what is its VPN requirement?",
        conversation_history=[{"role": "user", "content": "Tell me about Employee Handbook 2026"}],
    )
    assert "allowance" in pq.resolved_query.lower()
    assert len(pq.subquestions) >= 2
    assert len(pq.expanded_queries) >= 2


def test_hybrid_retrieval_dense_bm25_rrf_and_reranking(
    test_container: AppContainer,
    sample_files: dict[str, Path],
) -> None:
    # Ingest PDF, PPTX (exact SKU code), and XLSX synchronously
    for key, name in [("pdf", "Employee_Handbook.pdf"), ("pptx", "Product_Brief.pptx"), ("xlsx", "Quarterly_Metrics.xlsx")]:
        _, job, _ = test_container.document_service.submit_upload(
            filename=name,
            content=sample_files[key].read_bytes(),
            background=False,
        )
        assert job.status == "completed", job.error

    # Exact product code & numerical retrieval (BM25 + Dense + Rerank)
    results, insp = test_container.hybrid_retriever.retrieve(
        "What is the TDP and TOPS performance of SKU-ORION-9X?"
    )
    assert len(results) >= 1
    assert results[0]["filename"] == "Product_Brief.pptx"
    assert "64 TOPS" in results[0]["text"]
    assert insp.bm25_results and insp.dense_results and insp.reranked_results

    # Metadata filtering to a specific document
    doc_pdf = test_container.db.get_document_by_filename("Employee_Handbook.pdf")
    assert doc_pdf is not None
    filtered_res, _ = test_container.hybrid_retriever.retrieve(
        "annual leave days",
        document_ids=[doc_pdf.document_id],
    )
    assert filtered_res
    assert all(r["document_id"] == doc_pdf.document_id for r in filtered_res)
    assert any("22 days" in r["text"] for r in filtered_res)
