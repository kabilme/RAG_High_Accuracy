"""Accuracy evaluation test cases, suite runner, and hardware benchmark API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.app.api.deps import get_container, require_auth
from backend.app.container import AppContainer
from backend.app.database.schemas import EvaluationTestCase

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"], dependencies=[Depends(require_auth)])


class RunEvaluationRequest(BaseModel):
    case_ids: list[str] | None = None


@router.get("/cases")
def list_test_cases(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"cases": [c.model_dump() for c in container.db.list_test_cases()]}


@router.post("/cases")
def save_test_case(
    case: EvaluationTestCase,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    saved = container.db.save_test_case(case)
    return {"case": saved.model_dump()}


@router.delete("/cases/{case_id}")
def delete_test_case(case_id: str, container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    if not container.db.delete_test_case(case_id):
        raise HTTPException(status_code=404, detail="Test case not found.")
    return {"deleted": True, "case_id": case_id}


@router.post("/cases/seed-defaults")
def seed_default_cases(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Create starter evaluation test cases including an unanswerable insufficient-evidence check."""
    docs = container.db.list_documents()
    doc_name = docs[0].filename if docs else ""
    defaults = [
        EvaluationTestCase(
            question="What is the secret quantum launch authorization override code for Mars Colony 9?",
            expected_answer="I could not find sufficient supporting information in the indexed documents to answer this question reliably.",
            expected_document="",
            category="insufficient_evidence",
            expect_insufficient_evidence=True,
        ),
    ]
    if docs:
        chunks = container.db.get_document_chunks(docs[0].document_id, include_parents=False)
        if chunks:
            sample = chunks[0]
            snippet = sample.chunk_text[:180]
            defaults.append(
                EvaluationTestCase(
                    question=f"Summarize the main details in {doc_name} ({sample.section or 'opening section'}).",
                    expected_answer=snippet,
                    expected_document=doc_name,
                    expected_page_or_section=str(sample.page_number),
                    relevant_supporting_text=snippet,
                    category="exact_factual",
                    expect_insufficient_evidence=False,
                )
            )
    saved = [container.db.save_test_case(c).model_dump() for c in defaults]
    return {"seeded": saved}


@router.post("/run")
def run_evaluation(
    req: RunEvaluationRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    try:
        report = container.eval_runner.run_suite(case_ids=req.case_ids)
        return {"report": report.model_dump()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc


@router.get("/reports")
def list_evaluation_reports(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"reports": [r.model_dump() for r in container.db.list_evaluation_reports()]}


@router.post("/benchmark")
def run_benchmark(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    res = container.benchmark.run()
    return {"benchmark": res.model_dump()}


@router.get("/benchmarks")
def list_benchmarks(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"benchmarks": [b.model_dump() for b in container.db.list_benchmark_results()]}

