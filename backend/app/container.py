"""Central dependency container initializing and coordinating all RAG subsystems."""

from __future__ import annotations

import logging
import threading

from backend.app.config import AppSettings
from backend.app.database.schemas import HardwareProfileRecord
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.database.vector_store import LocalVectorStore
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.evaluation.evaluation_runner import EvaluationRunner
from backend.app.evaluation.hardware_benchmark import HardwareBenchmark
from backend.app.hardware.device_manager import DeviceManager
from backend.app.llm.llama_engine import LlamaEngine
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.retrieval.dense_retriever import DenseRetriever
from backend.app.retrieval.hybrid_retriever import HybridRetriever
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.services.chat_service import ChatService
from backend.app.services.document_service import DocumentService
from backend.app.services.resource_monitor import ResourceMonitor
from backend.app.utils.helpers import new_id, utc_now_iso
from backend.app.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


class AppContainer:
    """Wires together hardware, databases, ingestion, retrieval, LLM, evaluation, and services."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or AppSettings()
        self.settings.ensure_directories()
        setup_logging(self.settings.logs_dir, self.settings.log_level)

        self.db = SQLiteManager(self.settings.sqlite_path)
        self._apply_persisted_config()

        self.device_manager = DeviceManager(self.settings)
        self.vector_store = LocalVectorStore(self.settings.vector_db_path)
        self.bm25 = BM25Retriever(self.settings.indexes_dir)
        self.embedding_service = EmbeddingService(self.settings, self.device_manager)
        self.reranker = CrossEncoderReranker(self.settings, self.device_manager)
        self.llama_engine = LlamaEngine(self.settings, self.device_manager)

        self.dense_retriever = DenseRetriever(self.embedding_service, self.vector_store)
        self.hybrid_retriever = HybridRetriever(
            settings=self.settings,
            db=self.db,
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25,
            reranker=self.reranker,
        )
        self.rag_pipeline = RAGPipeline(
            settings=self.settings,
            db=self.db,
            retriever=self.hybrid_retriever,
            llama_engine=self.llama_engine,
        )
        self.document_service = DocumentService(
            settings=self.settings,
            db=self.db,
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
            bm25=self.bm25,
        )
        self.chat_service = ChatService(self.db, self.rag_pipeline)
        self.resource_monitor = ResourceMonitor(
            settings=self.settings,
            device_manager=self.device_manager,
            db=self.db,
            vector_store=self.vector_store,
            bm25=self.bm25,
            embedding_service=self.embedding_service,
            reranker=self.reranker,
            llama_engine=self.llama_engine,
        )
        self.eval_runner = EvaluationRunner(
            settings=self.settings,
            db=self.db,
            pipeline=self.rag_pipeline,
            embedding_service=self.embedding_service,
            reranker=self.reranker,
            llama_engine=self.llama_engine,
        )
        self.benchmark = HardwareBenchmark(
            db=self.db,
            device_manager=self.device_manager,
            embedding_service=self.embedding_service,
            reranker=self.reranker,
            llama_engine=self.llama_engine,
        )
        self._startup_lock = threading.Lock()

    def _apply_persisted_config(self) -> None:
        saved = self.db.get_all_config()
        if not saved:
            return
        valid_fields = set(AppSettings.model_fields.keys())
        updates = {k: v for k, v in saved.items() if k in valid_fields}
        if updates:
            merged = self.settings.model_copy(update=updates)
            for k in updates:
                setattr(self.settings, k, getattr(merged, k))
            self.settings.ensure_directories()
            setup_logging(self.settings.logs_dir, self.settings.log_level)

    def startup(self, load_models: bool = True) -> None:
        with self._startup_lock:
            snap = self.device_manager.refresh_hardware()
            self.device_manager.build_execution_plans()

            # Rebuild BM25 index from SQLite if index file is missing while chunks exist
            if self.bm25.count() == 0:
                all_children = self.db.list_all_child_chunks()
                if all_children:
                    logger.info("Rebuilding BM25 index from %d persisted chunks.", len(all_children))
                    self.bm25.rebuild_from_chunks(all_children)

            if load_models:
                try:
                    self.embedding_service.ensure_loaded()
                except Exception as exc:
                    logger.error("Embedding service failed during startup: %s", exc)

                if self.settings.reranker_enabled:
                    try:
                        self.reranker.ensure_loaded()
                    except Exception as exc:
                        logger.error("Reranker failed during startup: %s", exc)

                try:
                    self.llama_engine.load_model(self.settings.llm_model_path or None)
                except Exception as exc:
                    logger.error("LLM failed during startup (non-fatal): %s", exc)

            self.persist_hardware_profile(snap)

    def persist_hardware_profile(self, snap=None) -> HardwareProfileRecord:
        snap = snap or self.device_manager.snapshot
        gpu = self.device_manager.gpu_manager.get_primary_gpu(snap)
        plans = self.device_manager.plans or self.device_manager.build_execution_plans()
        record = HardwareProfileRecord(
            hardware_profile_id=new_id("hw"),
            cpu_model=snap.cpu_model,
            total_ram=snap.total_ram_mb,
            gpu_model=gpu.name if gpu else None,
            total_vram=gpu.total_vram_mb if gpu else None,
            selected_backend=plans["llm"].backend if "llm" in plans else "cpu",
            inference_device=self.llama_engine.active_device
            if self.llama_engine.active_device != "uninitialized"
            else plans["llm"].selected_device,
            embedding_device=self.embedding_service.active_device
            if self.embedding_service.active_device != "uninitialized"
            else plans["embedding"].selected_device,
            reranker_device=self.reranker.active_device
            if self.reranker.active_device != "uninitialized"
            else plans["reranker"].selected_device,
            last_detected_at=utc_now_iso(),
        )
        self.db.save_hardware_profile(record)
        return record

    def restart_model_services(self) -> None:
        """Safely restart LLM, embedding, and reranker services after mode/settings changes."""
        self.device_manager.refresh_hardware()
        self.device_manager.build_execution_plans()
        self.llama_engine.unload()
        self.embedding_service.reload(self.settings.embedding_model)
        if self.settings.reranker_enabled:
            self.reranker.reload(self.settings.reranker_model)
        else:
            self.reranker.unload()
        self.llama_engine.load_model(self.settings.llm_model_path or None)
        self.persist_hardware_profile()

    def shutdown(self) -> None:
        self.document_service.shutdown()
        self.llama_engine.unload()
        self.embedding_service.manager.unload()
        self.reranker.unload()
        self.vector_store.close()
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.FileHandler):
                root_logger.removeHandler(handler)
                handler.close()

