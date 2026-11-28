"""Document ingestion, background job scheduling, duplicate detection, and atomic indexing."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from backend.app.config import AppSettings
from backend.app.database.schemas import DocumentRecord, IngestionJobStatus
from backend.app.database.sqlite_manager import SQLiteManager
from backend.app.database.vector_store import EmbeddingMismatchError, LocalVectorStore
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.ingestion.chunking import StructureAwareChunker
from backend.app.ingestion.document_loader import DocumentLoader
from backend.app.ingestion.text_cleaner import DocumentCorruptedOrEmptyError
from backend.app.retrieval.bm25_retriever import BM25Retriever
from backend.app.utils.file_validation import safe_resolve_under, validate_upload_bytes
from backend.app.utils.helpers import new_id, utc_now_iso

logger = logging.getLogger(__name__)


class DocumentService:
    """Coordinates file validation, parsing, chunking, embedding, Qdrant, and BM25 indexing."""

    def __init__(
        self,
        settings: AppSettings,
        db: SQLiteManager,
        vector_store: LocalVectorStore,
        embedding_service: EmbeddingService,
        bm25: BM25Retriever,
    ) -> None:
        self.settings = settings
        self.db = db
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.bm25 = bm25
        self.loader = DocumentLoader(settings)
        self._index_lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ingest")

    def _build_chunker(self) -> StructureAwareChunker:
        return StructureAwareChunker(
            parent_chunk_tokens=self.settings.chunk_size_tokens,
            parent_overlap_tokens=self.settings.chunk_overlap_tokens,
            child_chunk_tokens=self.settings.child_chunk_tokens,
            child_overlap_tokens=self.settings.child_chunk_overlap_tokens,
            min_chunk_tokens=self.settings.min_chunk_tokens,
            max_chunk_tokens=self.settings.max_chunk_tokens,
        )

    def submit_upload(
        self,
        filename: str,
        content: bytes,
        background: bool = True,
    ) -> tuple[DocumentRecord, IngestionJobStatus, bool]:
        """Validate upload, detect duplicates, store locally, and schedule indexing.

        Returns:
            (DocumentRecord, IngestionJobStatus, is_duplicate)
        """
        safe_name, file_type, file_hash = validate_upload_bytes(
            filename=filename,
            content=content,
            max_size_mb=self.settings.max_upload_size_mb,
        )

        # Duplicate detection: skip unnecessary reprocessing if hash already indexed cleanly
        existing = self.db.get_document_by_hash(file_hash)
        if existing and existing.indexing_status == "indexed" and existing.embedding_model == self.settings.embedding_model:
            job = IngestionJobStatus(
                job_id=new_id("job"),
                document_id=existing.document_id,
                filename=existing.filename,
                status="skipped_duplicate",
                stage="completed",
                progress_pct=100,
                message=f"Duplicate of '{existing.filename}' already indexed; skipped reprocessing.",
                started_at=utc_now_iso(),
                finished_at=utc_now_iso(),
            )
            self.db.upsert_job(job)
            return existing, job, True

        # If a file with the exact same filename changed content, replace/update cleanly
        same_name_doc = self.db.get_document_by_filename(safe_name)
        if same_name_doc and same_name_doc.file_hash != file_hash:
            logger.info("Document '%s' changed hash; removing obsolete version before re-ingesting.", safe_name)
            self.delete_document(same_name_doc.document_id)

        doc_id = new_id("doc")
        docs_dir = Path(self.settings.documents_dir)
        docs_dir.mkdir(parents=True, exist_ok=True)
        stored_path = safe_resolve_under(docs_dir, f"{doc_id}_{safe_name}")
        stored_path.write_bytes(content)

        doc = DocumentRecord(
            document_id=doc_id,
            filename=safe_name,
            file_hash=file_hash,
            file_path=str(stored_path),
            file_type=file_type,
            file_size_bytes=len(content),
            uploaded_at=utc_now_iso(),
            processing_status="queued",
            indexing_status="pending",
            embedding_model=self.settings.embedding_model,
        )
        self.db.upsert_document(doc)

        job = IngestionJobStatus(
            job_id=new_id("job"),
            document_id=doc_id,
            filename=safe_name,
            status="queued",
            stage="queued",
            progress_pct=5,
            message="Queued for document processing.",
            started_at=utc_now_iso(),
        )
        self.db.upsert_job(job)

        if background:
            self._executor.submit(self._process_document_sync, doc_id, job.job_id)
        else:
            self._process_document_sync(doc_id, job.job_id)
            doc = self.db.get_document(doc_id) or doc
            jobs = [j for j in self.db.list_jobs(20) if j.job_id == job.job_id]
            if jobs:
                job = jobs[0]
        return doc, job, False

    def _update_job(
        self,
        job_id: str,
        doc_id: str,
        filename: str,
        status: str,
        stage: str,
        progress: int,
        message: str,
        error: str | None = None,
        finished: bool = False,
    ) -> None:
        self.db.upsert_job(
            IngestionJobStatus(
                job_id=job_id,
                document_id=doc_id,
                filename=filename,
                status=status,
                stage=stage,
                progress_pct=progress,
                message=message,
                error=error,
                started_at=utc_now_iso(),
                finished_at=utc_now_iso() if finished else None,
            )
        )

    def _process_document_sync(self, document_id: str, job_id: str) -> None:
        t0 = time.perf_counter()
        doc = self.db.get_document(document_id)
        if not doc:
            return

        doc.processing_status = "processing"
        doc.processing_error = None
        self.db.upsert_document(doc)

        try:
            self._update_job(job_id, doc.document_id, doc.filename, "processing", "parsing", 20, "Extracting text, tables, and structure...")
            extracted = self.loader.load_and_clean(Path(doc.file_path), doc.filename, doc.file_type)

            # Save processed pages JSON for instant document preview & OCR review
            self._save_processed_preview(doc.document_id, extracted)

            self._update_job(job_id, doc.document_id, doc.filename, "processing", "chunking", 45, "Applying structure-aware hierarchical chunking...")
            chunker = self._build_chunker()
            chunks = chunker.chunk_document(
                doc=extracted,
                document_id=doc.document_id,
                file_hash=doc.file_hash,
                embedding_model=self.settings.embedding_model,
            )
            child_chunks = [c for c in chunks if not c.is_parent]
            if not child_chunks:
                raise DocumentCorruptedOrEmptyError(f"Document '{doc.filename}' produced 0 indexable chunks.")

            self._update_job(job_id, doc.document_id, doc.filename, "processing", "embedding", 70, f"Generating local embeddings for {len(child_chunks)} chunks...")
            texts_to_embed = [
                f"{c.heading}\n{c.chunk_text}".strip() if c.heading else c.chunk_text
                for c in child_chunks
            ]
            vectors = self.embedding_service.embed_documents(texts_to_embed)

            self._update_job(job_id, doc.document_id, doc.filename, "processing", "indexing", 90, "Persisting vectors, BM25 index, and SQLite metadata...")
            with self._index_lock:
                # Remove stale artifacts before storing updated chunks
                self.vector_store.delete_document_vectors(doc.document_id)
                self.bm25.remove_document(doc.document_id)

                try:
                    self.vector_store.upsert_chunks(child_chunks, vectors, self.embedding_service.model_id)
                except EmbeddingMismatchError:
                    raise
                self.db.replace_document_chunks(doc.document_id, chunks)
                self.bm25.add_chunks(child_chunks)

                doc.page_count = extracted.page_count
                doc.chunk_count = len(child_chunks)
                doc.embedding_model = self.embedding_service.model_id
                doc.ocr_used = extracted.ocr_used
                doc.ocr_confidence = extracted.ocr_confidence
                doc.processing_status = "warning" if extracted.warnings else "completed"
                doc.processing_error = "; ".join(extracted.warnings) if extracted.warnings else None
                doc.indexing_status = "indexed"
                self.db.upsert_document(doc)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._update_job(
                job_id,
                doc.document_id,
                doc.filename,
                "completed",
                "completed",
                100,
                f"Indexed {len(child_chunks)} child chunks across {extracted.page_count} page(s) in {elapsed_ms:.0f} ms.",
                finished=True,
            )
            logger.info(
                "Document ingested: doc_id=%s filename=%s pages=%d chunks=%d ms=%.1f ocr=%s",
                doc.document_id,
                doc.filename,
                doc.page_count,
                doc.chunk_count,
                elapsed_ms,
                doc.ocr_used,
            )
        except Exception as exc:
            err_msg = str(exc)
            logger.error(
                "Document processing failed for doc_id=%s filename=%s: %s",
                doc.document_id,
                doc.filename,
                err_msg,
            )
            doc.processing_status = "failed"
            doc.indexing_status = "failed"
            doc.processing_error = err_msg
            self.db.upsert_document(doc)
            self._update_job(
                job_id,
                doc.document_id,
                doc.filename,
                "failed",
                "failed",
                100,
                f"Failed: {err_msg}",
                error=err_msg,
                finished=True,
            )

    def _save_processed_preview(self, document_id: str, extracted: Any) -> None:
        proc_dir = Path(self.settings.processed_dir)
        proc_dir.mkdir(parents=True, exist_ok=True)
        pages_map: dict[int, list[dict[str, Any]]] = {}
        for blk in extracted.blocks:
            pages_map.setdefault(blk.page_number, []).append(
                {
                    "heading": blk.heading,
                    "section": blk.section,
                    "block_type": blk.block_type,
                    "ocr_used": blk.ocr_used,
                    "ocr_confidence": blk.ocr_confidence,
                    "text": blk.text,
                }
            )
        preview = {
            "filename": extracted.filename,
            "file_type": extracted.file_type,
            "page_count": extracted.page_count,
            "ocr_used": extracted.ocr_used,
            "ocr_confidence": extracted.ocr_confidence,
            "scanned_pages": extracted.scanned_pages,
            "warnings": extracted.warnings,
            "metadata": extracted.metadata,
            "pages": [
                {"page_number": p, "blocks": pages_map[p]}
                for p in sorted(pages_map.keys())
            ],
        }
        (proc_dir / f"{document_id}.json").write_text(
            json.dumps(preview, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_document_preview(self, document_id: str) -> dict[str, Any]:
        proc_file = Path(self.settings.processed_dir) / f"{document_id}.json"
        if proc_file.exists():
            return json.loads(proc_file.read_text(encoding="utf-8"))
        # Fallback to chunks stored in SQLite
        doc = self.db.get_document(document_id)
        if not doc:
            raise FileNotFoundError(f"Document '{document_id}' not found.")
        chunks = self.db.get_document_chunks(document_id, include_parents=True)
        return {
            "filename": doc.filename,
            "file_type": doc.file_type,
            "page_count": doc.page_count,
            "ocr_used": doc.ocr_used,
            "ocr_confidence": doc.ocr_confidence,
            "pages": [
                {
                    "page_number": c.page_number,
                    "blocks": [{"heading": c.heading, "section": c.section, "text": c.chunk_text}],
                }
                for c in chunks
            ],
        }

    def reindex_document(self, document_id: str, background: bool = False) -> IngestionJobStatus:
        doc = self.db.get_document(document_id)
        if not doc:
            raise FileNotFoundError(f"Document '{document_id}' not found.")
        job = IngestionJobStatus(
            job_id=new_id("job"),
            document_id=doc.document_id,
            filename=doc.filename,
            status="queued",
            stage="queued",
            progress_pct=5,
            message="Scheduled for re-indexing.",
            started_at=utc_now_iso(),
        )
        self.db.upsert_job(job)
        if background:
            self._executor.submit(self._process_document_sync, doc.document_id, job.job_id)
        else:
            self._process_document_sync(doc.document_id, job.job_id)
            jobs = [j for j in self.db.list_jobs(20) if j.job_id == job.job_id]
            if jobs:
                job = jobs[0]
        return job

    def reindex_all(self, new_embedding_model: str | None = None) -> dict[str, Any]:
        """Controlled re-indexing procedure across all documents when embedding model changes."""
        with self._index_lock:
            if new_embedding_model:
                self.settings.embedding_model = new_embedding_model
                self.embedding_service.reload(new_embedding_model)
            dim = self.embedding_service.dimension
            self.vector_store.reset_collection(self.embedding_service.model_id, dim)

            docs = self.db.list_documents()
            self.bm25.rebuild_from_chunks([])
            reindexed = 0
            failed = 0
            for doc in docs:
                if not Path(doc.file_path).exists():
                    failed += 1
                    continue
                job = self.reindex_document(doc.document_id, background=False)
                if job.status == "completed":
                    reindexed += 1
                else:
                    failed += 1
            return {
                "embedding_model": self.embedding_service.model_id,
                "dimension": dim,
                "reindexed": reindexed,
                "failed": failed,
            }

    def delete_document(self, document_id: str) -> bool:
        with self._index_lock:
            doc = self.db.get_document(document_id)
            if not doc:
                return False
            self.vector_store.delete_document_vectors(document_id)
            self.bm25.remove_document(document_id)
            deleted = self.db.delete_document(document_id)

            # Safely remove stored uploaded & processed files
            try:
                fpath = Path(doc.file_path)
                if fpath.exists():
                    fpath.unlink()
                proc_file = Path(self.settings.processed_dir) / f"{document_id}.json"
                if proc_file.exists():
                    proc_file.unlink()
            except OSError as exc:
                logger.warning("Could not delete disk artifact for %s: %s", document_id, exc)
            return deleted

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
