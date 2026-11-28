"""Repeatable RAG evaluation suite runner generating persisted JSON & Markdown reports."""

from __future__ import annotations

import json
import time
from pathlib import Path

from backend.app.config import AppSettings
from backend.app.database.schemas import (
    EvaluationCaseResult,
    EvaluationReport,
    EvaluationTestCase,
)
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.evaluation.generation_metrics import compute_generation_metrics
from backend.app.evaluation.retrieval_metrics import compute_retrieval_metrics
from backend.app.llm.llama_engine import LlamaEngine
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.utils.helpers import new_id, utc_now_iso


class EvaluationRunner:
    """Runs end-to-end retrieval & generation evaluation across saved test cases."""

    def __init__(
        self,
        settings: AppSettings,
        db: SQLiteManager,
        pipeline: RAGPipeline,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker,
        llama_engine: LlamaEngine,
    ) -> None:
        self.settings = settings
        self.db = db
        self.pipeline = pipeline
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.llama_engine = llama_engine

    def run_suite(self, case_ids: list[str] | None = None) -> EvaluationReport:
        all_cases = self.db.list_test_cases()
        cases = [c for c in all_cases if not case_ids or c.case_id in case_ids]
        if not cases:
            raise ValueError("No evaluation test cases found. Create at least one test case first.")

        results: list[EvaluationCaseResult] = []
        for tc in cases:
            t0 = time.perf_counter()
            rag_res = self.pipeline.run(query=tc.question)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            retrieved_dicts = [r.model_dump() for r in rag_res.inspection.reranked_results]
            ret_m = compute_retrieval_metrics(
                retrieved_chunks=retrieved_dicts,
                expected_document=tc.expected_document,
                expected_page_or_section=tc.expected_page_or_section,
                relevant_supporting_text=tc.relevant_supporting_text,
            )
            gen_m = compute_generation_metrics(
                question=tc.question,
                expected_answer=tc.expected_answer,
                expected_document=tc.expected_document,
                relevant_supporting_text=tc.relevant_supporting_text,
                expect_insufficient_evidence=tc.expect_insufficient_evidence,
                rag_response=rag_res,
                embedding_service=self.embedding_service,
            )

            results.append(
                EvaluationCaseResult(
                    case_id=tc.case_id or "",
                    question=tc.question,
                    category=tc.category,
                    recall_at_k=ret_m["recall_at_k"],
                    precision_at_k=ret_m["precision_at_k"],
                    mrr=ret_m["mrr"],
                    map_score=ret_m["map"],
                    ndcg=ret_m["ndcg"],
                    answer_correctness=gen_m["answer_correctness"],
                    answer_relevance=gen_m["answer_relevance"],
                    faithfulness=gen_m["faithfulness"],
                    citation_accuracy=gen_m["citation_accuracy"],
                    evidence_coverage=gen_m["evidence_coverage"],
                    hallucination_detected=gen_m["hallucination_detected"],
                    insufficient_evidence_handled=gen_m["insufficient_evidence_handled"],
                    latency_ms=latency_ms,
                    generated_answer=rag_res.answer[:1000],
                    retrieved_sources=[c.citation_reference for c in rag_res.sources],
                )
            )

        n = len(results)
        non_refusal = [r for r, tc in zip(results, cases) if not tc.expect_insufficient_evidence]
        m_den = max(len(non_refusal), 1)

        retrieval_summary = {
            "recall_at_k": round(sum(r.recall_at_k for r in non_refusal) / m_den, 4),
            "precision_at_k": round(sum(r.precision_at_k for r in non_refusal) / m_den, 4),
            "mrr": round(sum(r.mrr for r in non_refusal) / m_den, 4),
            "map": round(sum(r.map_score for r in non_refusal) / m_den, 4),
            "ndcg": round(sum(r.ndcg for r in non_refusal) / m_den, 4),
        }
        generation_summary = {
            "answer_correctness": round(sum(r.answer_correctness for r in results) / n, 4),
            "answer_relevance": round(sum(r.answer_relevance for r in results) / n, 4),
            "faithfulness": round(sum(r.faithfulness for r in results) / n, 4),
            "citation_accuracy": round(sum(r.citation_accuracy for r in results) / n, 4),
            "evidence_coverage": round(sum(r.evidence_coverage for r in results) / n, 4),
            "hallucination_rate": round(sum(1 for r in results if r.hallucination_detected) / n, 4),
            "insufficient_evidence_accuracy": round(sum(1 for r in results if r.insufficient_evidence_handled) / n, 4),
        }

        report = EvaluationReport(
            report_id=new_id("eval"),
            created_at=utc_now_iso(),
            hardware_mode=self.settings.execution_mode,
            llm_device=self.llama_engine.active_device,
            embedding_device=self.embedding_service.active_device,
            reranker_device=self.reranker.active_device,
            total_cases=n,
            retrieval_summary=retrieval_summary,
            generation_summary=generation_summary,
            avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
            cases=results,
        )
        self.db.save_evaluation_report(report)
        self._export_report_files(report)
        return report

    def _export_report_files(self, report: EvaluationReport) -> None:
        out_dir = Path(self.settings.evaluation_dir) / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{report.report_id}.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        md_lines = [
            f"# Evaluation Report `{report.report_id}`",
            f"- Created: {report.created_at}",
            f"- Execution Mode: `{report.hardware_mode}` | LLM: `{report.llm_device}` | Embeddings: `{report.embedding_device}` | Reranker: `{report.reranker_device}`",
            f"- Total Cases: {report.total_cases} | Avg Latency: {report.avg_latency_ms} ms",
            "",
            "## Retrieval Metrics",
            *(f"- **{k}**: {v}" for k, v in report.retrieval_summary.items()),
            "",
            "## Generation Metrics",
            *(f"- **{k}**: {v}" for k, v in report.generation_summary.items()),
        ]
        (out_dir / f"{report.report_id}.md").write_text("\n".join(md_lines), encoding="utf-8")

