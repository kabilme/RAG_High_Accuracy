"""Tests for retrieval evaluation metrics, generation metrics, and report export."""

from __future__ import annotations

from pathlib import Path

from backend.app.container import AppContainer
from backend.app.database.schemas import EvaluationTestCase
from backend.app.evaluation.retrieval_metrics import compute_retrieval_metrics


def test_retrieval_metrics_math() -> None:
    chunks = [
        {"filename": "other.pdf", "page_number": 1, "section": "Intro", "text": "irrelevant text"},
        {"filename": "handbook.pdf", "page_number": 2, "section": "Leave", "text": "Employees get 22 days leave"},
        {"filename": "handbook.pdf", "page_number": 3, "section": "Leave", "text": "Carryover up to 5 days"},
    ]
    m = compute_retrieval_metrics(
        retrieved_chunks=chunks,
        expected_document="handbook.pdf",
        expected_page_or_section="2",
        relevant_supporting_text="22 days leave",
    )
    assert m["recall_at_k"] == 1.0
    assert m["mrr"] == 0.5  # First relevant item at rank 2
    assert 0.0 < m["precision_at_k"] < 1.0
    assert 0.0 < m["ndcg"] <= 1.0


def test_evaluation_runner_and_report_export(
    test_container: AppContainer,
    sample_files: dict[str, Path],
) -> None:
    test_container.document_service.submit_upload(
        "Notes.txt", sample_files["txt"].read_bytes(), background=False
    )
    tc = test_container.db.save_test_case(
        EvaluationTestCase(
            question="What is the quantum override password for Pluto Base?",
            expected_answer="I could not find sufficient supporting information",
            category="insufficient_evidence",
            expect_insufficient_evidence=True,
        )
    )
    report = test_container.eval_runner.run_suite(case_ids=[tc.case_id])
    assert report.total_cases == 1
    assert report.generation_summary["insufficient_evidence_accuracy"] == 1.0
    assert report.generation_summary["hallucination_rate"] == 0.0
    report_dir = Path(test_container.settings.evaluation_dir) / "reports"
    assert (report_dir / f"{report.report_id}.json").exists()
    assert (report_dir / f"{report.report_id}.md").exists()

