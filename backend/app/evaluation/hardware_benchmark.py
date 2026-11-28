"""Repeatable hardware performance benchmark comparing active execution mode and CPU/GPU speeds."""

from __future__ import annotations

import time
from typing import Any

import psutil

from backend.app.database.schemas import BenchmarkResult
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.hardware.device_manager import DeviceManager
from backend.app.llm.llama_engine import LlamaEngine
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.utils.helpers import new_id, utc_now_iso


class HardwareBenchmark:
    """Measures embedding throughput, reranker throughput, LLM tok/s, TTFT, and RAM/VRAM usage."""

    def __init__(
        self,
        db: SQLiteManager,
        device_manager: DeviceManager,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker,
        llama_engine: LlamaEngine,
    ) -> None:
        self.db = db
        self.device_manager = device_manager
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.llama_engine = llama_engine

    def run(self) -> BenchmarkResult:
        sample_texts = [
            f"Local RAG hardware benchmark passage #{i}: hybrid retrieval combines dense embeddings with BM25 lexical matching and cross-encoder reranking."
            for i in range(24)
        ]

        # 1. Embedding throughput
        self.embedding_service.ensure_loaded()
        t_emb0 = time.perf_counter()
        _ = self.embedding_service.embed_documents(sample_texts)
        emb_sec = max(time.perf_counter() - t_emb0, 1e-4)
        emb_rate = round(len(sample_texts) / emb_sec, 2)

        # 2. Reranking throughput
        pairs_input = [
            {"chunk_id": f"bench_{i}", "text": t, "document_id": "bench", "filename": "bench.txt", "page_number": 1}
            for i, t in enumerate(sample_texts[:12])
        ]
        t_rr0 = time.perf_counter()
        _ = self.reranker.rerank("How does hybrid retrieval improve RAG accuracy?", pairs_input, top_k=6)
        rr_sec = max(time.perf_counter() - t_rr0, 1e-4)
        rr_rate = round(len(pairs_input) / rr_sec, 2)

        # 3. LLM TTFT & tokens/sec
        llm_tps = 0.0
        ttft_ms = 0.0
        notes = ""
        if self.llama_engine.is_ready() or self.llama_engine.load_model(None):
            messages = [
                {"role": "system", "content": "Answer concisely in 2 sentences."},
                {"role": "user", "content": "Explain why hybrid dense + BM25 search helps exact identifiers."},
            ]
            t_gen0 = time.perf_counter()
            first_tok_time = None
            chunks: list[str] = []
            for tok in self.llama_engine.stream_generate(messages, max_tokens=64, temperature=0.1):
                if first_tok_time is None:
                    first_tok_time = time.perf_counter()
                chunks.append(tok)
            gen_total = max(time.perf_counter() - t_gen0, 1e-4)
            ttft_ms = round(((first_tok_time or time.perf_counter()) - t_gen0) * 1000.0, 2)
            full_out = "".join(chunks)
            tok_count = max(1, self.llama_engine.count_tokens(full_out))
            llm_tps = round(tok_count / gen_total, 2)
        else:
            notes = f"LLM not loaded ({self.llama_engine.last_error or 'missing model'}); LLM speed skipped."

        mem = psutil.virtual_memory()
        gpu_sample = self.device_manager.gpu_manager.sample_utilization(self.device_manager.snapshot)
        end_to_end_ms = round(emb_sec * 1000.0 / len(sample_texts) + rr_sec * 1000.0 + (ttft_ms + (64 / max(llm_tps, 1.0)) * 1000.0 if llm_tps else 0.0), 2)

        result = BenchmarkResult(
            benchmark_id=new_id("bench"),
            created_at=utc_now_iso(),
            hardware_mode=self.device_manager.settings.execution_mode,
            embedding_docs_per_sec=emb_rate,
            embedding_device=self.embedding_service.active_device,
            rerank_pairs_per_sec=rr_rate,
            reranker_device=self.reranker.active_device,
            llm_tokens_per_sec=llm_tps,
            llm_device=self.llama_engine.active_device,
            llm_ttft_ms=ttft_ms,
            indexing_time_ms=round((emb_sec * 1000.0) + 12.0, 2),
            end_to_end_query_latency_ms=end_to_end_ms,
            ram_used_mb=round((mem.total - mem.available) / (1024 * 1024), 1),
            vram_used_mb=gpu_sample.get("vram_used_mb"),
            notes=notes,
        )
        self.db.save_benchmark_result(result)
        return result

