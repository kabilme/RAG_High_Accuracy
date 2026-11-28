"""Thread-safe SQLite metadata, conversation, configuration, and evaluation store."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from backend.app.database.schemas import (
    BenchmarkResult,
    ChunkRecord,
    CitationReference,
    ConversationRecord,
    DocumentRecord,
    EvaluationReport,
    EvaluationTestCase,
    HardwareProfileRecord,
    IngestionJobStatus,
    MessageRecord,
)
from backend.app.utils.helpers import new_id, utc_now_iso

logger = logging.getLogger(__name__)


class SQLiteManager:
    """Manages persistent SQLite storage with WAL mode and serialized transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    processing_status TEXT NOT NULL DEFAULT 'queued',
                    processing_error TEXT,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    embedding_model TEXT,
                    indexing_status TEXT NOT NULL DEFAULT 'pending',
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    ocr_confidence REAL
                );
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    section TEXT NOT NULL DEFAULT '',
                    page_number INTEGER NOT NULL DEFAULT 1,
                    page_end INTEGER NOT NULL DEFAULT 1,
                    sequence_number INTEGER NOT NULL DEFAULT 0,
                    parent_chunk_id TEXT,
                    is_parent INTEGER NOT NULL DEFAULT 0,
                    embedding_model TEXT NOT NULL DEFAULT '',
                    source_filename TEXT NOT NULL DEFAULT '',
                    file_hash TEXT NOT NULL DEFAULT '',
                    token_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_chunk_id);

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    title TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    feedback INTEGER,
                    inspection_json TEXT,
                    validation_json TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);

                CREATE TABLE IF NOT EXISTS message_sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    relevance_rank INTEGER NOT NULL DEFAULT 1,
                    citation_reference TEXT NOT NULL,
                    filename TEXT NOT NULL DEFAULT '',
                    page_number INTEGER NOT NULL DEFAULT 1,
                    section TEXT NOT NULL DEFAULT '',
                    heading TEXT NOT NULL DEFAULT '',
                    excerpt TEXT NOT NULL DEFAULT '',
                    rerank_score REAL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (message_id) REFERENCES messages(message_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_msg_sources_msg ON message_sources(message_id);

                CREATE TABLE IF NOT EXISTS application_configuration (
                    configuration_id TEXT PRIMARY KEY,
                    configuration_key TEXT UNIQUE NOT NULL,
                    configuration_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hardware_profiles (
                    hardware_profile_id TEXT PRIMARY KEY,
                    cpu_model TEXT NOT NULL,
                    total_ram INTEGER NOT NULL,
                    gpu_model TEXT,
                    total_vram INTEGER,
                    selected_backend TEXT NOT NULL,
                    inference_device TEXT NOT NULL,
                    embedding_device TEXT NOT NULL,
                    reranker_device TEXT NOT NULL,
                    last_detected_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress_pct INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS evaluation_test_cases (
                    case_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    expected_answer TEXT NOT NULL DEFAULT '',
                    expected_document TEXT NOT NULL DEFAULT '',
                    expected_page_or_section TEXT NOT NULL DEFAULT '',
                    relevant_supporting_text TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'exact_factual',
                    expect_insufficient_evidence INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_reports (
                    report_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_results (
                    benchmark_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    benchmark_json TEXT NOT NULL
                );
                """
            )

    def health_check(self) -> bool:
        try:
            with self.transaction() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.error("SQLite health check failed: %s", exc)
            return False

    # --- Documents & Chunks ---

    def upsert_document(self, doc: DocumentRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_hash, file_path, file_type, file_size_bytes,
                    uploaded_at, processing_status, processing_error, page_count, chunk_count,
                    embedding_model, indexing_status, ocr_used, ocr_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_hash=excluded.file_hash,
                    file_path=excluded.file_path,
                    file_type=excluded.file_type,
                    file_size_bytes=excluded.file_size_bytes,
                    processing_status=excluded.processing_status,
                    processing_error=excluded.processing_error,
                    page_count=excluded.page_count,
                    chunk_count=excluded.chunk_count,
                    embedding_model=excluded.embedding_model,
                    indexing_status=excluded.indexing_status,
                    ocr_used=excluded.ocr_used,
                    ocr_confidence=excluded.ocr_confidence
                """,
                (
                    doc.document_id, doc.filename, doc.file_hash, doc.file_path, doc.file_type,
                    doc.file_size_bytes, doc.uploaded_at, doc.processing_status, doc.processing_error,
                    doc.page_count, doc.chunk_count, doc.embedding_model, doc.indexing_status,
                    1 if doc.ocr_used else 0, doc.ocr_confidence,
                ),
            )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM documents WHERE file_hash = ?", (file_hash,)).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document_by_filename(self, filename: str) -> DocumentRecord | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY uploaded_at DESC LIMIT 1",
                (filename,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(self, search: str | None = None) -> list[DocumentRecord]:
        with self.transaction() as conn:
            if search:
                like = f"%{search}%"
                rows = conn.execute(
                    "SELECT * FROM documents WHERE filename LIKE ? OR file_type LIKE ? ORDER BY uploaded_at DESC",
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
            return [self._row_to_doc(r) for r in rows]

    def delete_document(self, document_id: str) -> bool:
        with self.transaction() as conn:
            conn.execute("DELETE FROM message_sources WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            cur = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            return cur.rowcount > 0

    def replace_document_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, chunk_text, heading, section, page_number, page_end,
                    sequence_number, parent_chunk_id, is_parent, embedding_model, source_filename,
                    file_hash, token_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id, c.document_id, c.chunk_text, c.heading, c.section,
                        c.page_number, c.page_end, c.sequence_number, c.parent_chunk_id,
                        1 if c.is_parent else 0, c.embedding_model, c.source_filename,
                        c.file_hash, c.token_count, json.dumps(c.metadata, ensure_ascii=False),
                    )
                    for c in chunks
                ],
            )

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
            return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def get_document_chunks(self, document_id: str, include_parents: bool = True) -> list[ChunkRecord]:
        with self.transaction() as conn:
            if include_parents:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE document_id = ? ORDER BY sequence_number ASC",
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE document_id = ? AND is_parent = 0 ORDER BY sequence_number ASC",
                    (document_id,),
                ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def list_all_child_chunks(self) -> list[ChunkRecord]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE is_parent = 0 ORDER BY document_id, sequence_number ASC"
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def count_stats(self) -> dict[str, int]:
        with self.transaction() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            indexed_docs = conn.execute("SELECT COUNT(*) FROM documents WHERE indexing_status='indexed'").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 0").fetchone()[0]
            parent_chunks = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 1").fetchone()[0]
            return {
                "total_documents": int(docs),
                "indexed_documents": int(indexed_docs),
                "total_chunks": int(chunks),
                "total_parent_chunks": int(parent_chunks),
            }

    # --- Ingestion Jobs ---

    def upsert_job(self, job: IngestionJobStatus) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (job_id, document_id, filename, status, stage, progress_pct, message, error, started_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    stage=excluded.stage,
                    progress_pct=excluded.progress_pct,
                    message=excluded.message,
                    error=excluded.error,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at
                """,
                (
                    job.job_id, job.document_id, job.filename, job.status, job.stage,
                    job.progress_pct, job.message, job.error, job.started_at, job.finished_at,
                ),
            )

    def list_jobs(self, limit: int = 50) -> list[IngestionJobStatus]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs ORDER BY COALESCE(started_at, '') DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                IngestionJobStatus(
                    job_id=r["job_id"],
                    document_id=r["document_id"],
                    filename=r["filename"],
                    status=r["status"],
                    stage=r["stage"],
                    progress_pct=r["progress_pct"],
                    message=r["message"],
                    error=r["error"],
                    started_at=r["started_at"],
                    finished_at=r["finished_at"],
                )
                for r in rows
            ]

    # --- Conversations & Messages ---

    def create_conversation(self, title: str = "New Conversation", conversation_id: str | None = None) -> ConversationRecord:
        cid = conversation_id or new_id("conv")
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO conversations (conversation_id, created_at, updated_at, title) VALUES (?, ?, ?, ?)",
                (cid, now, now, title[:120]),
            )
        return ConversationRecord(conversation_id=cid, title=title[:120], created_at=now, updated_at=now, message_count=0)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT c.*, COUNT(m.message_id) AS msg_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.conversation_id
                WHERE c.conversation_id = ?
                GROUP BY c.conversation_id
                """,
                (conversation_id,),
            ).fetchone()
            if not row:
                return None
            return ConversationRecord(
                conversation_id=row["conversation_id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=int(row["msg_count"]),
            )

    def list_conversations(self) -> list[ConversationRecord]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.message_id) AS msg_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
            return [
                ConversationRecord(
                    conversation_id=r["conversation_id"],
                    title=r["title"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    message_count=int(r["msg_count"]),
                )
                for r in rows
            ]

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,))
            return cur.rowcount > 0

    def clear_conversation_messages(self, conversation_id: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (utc_now_iso(), conversation_id),
            )

    def add_message(self, msg: MessageRecord) -> None:
        now = msg.created_at or utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO messages (message_id, conversation_id, role, content, created_at, feedback, inspection_json, validation_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.message_id,
                    msg.conversation_id,
                    msg.role,
                    msg.content,
                    now,
                    msg.feedback,
                    msg.inspection.model_dump_json() if msg.inspection else None,
                    json.dumps(msg.validation_summary) if msg.validation_summary else None,
                ),
            )
            if msg.sources:
                conn.executemany(
                    """
                    INSERT INTO message_sources (
                        message_id, chunk_id, document_id, relevance_rank, citation_reference,
                        filename, page_number, section, heading, excerpt, rerank_score, verified
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            msg.message_id, s.chunk_id, s.document_id, s.relevance_rank,
                            s.citation_reference, s.filename, s.page_number, s.section,
                            s.heading, s.excerpt, s.rerank_score, 1 if s.verified else 0,
                        )
                        for s in msg.sources
                    ],
                )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, msg.conversation_id),
            )

    def update_conversation_title(self, conversation_id: str, title: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                (title[:120], utc_now_iso(), conversation_id),
            )

    def get_conversation_messages(self, conversation_id: str) -> list[MessageRecord]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (conversation_id,),
            ).fetchall()
            messages: list[MessageRecord] = []
            for r in rows:
                src_rows = conn.execute(
                    "SELECT * FROM message_sources WHERE message_id = ? ORDER BY relevance_rank ASC",
                    (r["message_id"],),
                ).fetchall()
                sources = [
                    CitationReference(
                        citation_id=idx + 1,
                        citation_reference=sr["citation_reference"],
                        chunk_id=sr["chunk_id"],
                        document_id=sr["document_id"],
                        filename=sr["filename"],
                        page_number=sr["page_number"],
                        section=sr["section"],
                        heading=sr["heading"],
                        excerpt=sr["excerpt"],
                        relevance_rank=sr["relevance_rank"],
                        rerank_score=sr["rerank_score"],
                        verified=bool(sr["verified"]),
                    )
                    for idx, sr in enumerate(src_rows)
                ]
                from backend.app.database.schemas import RetrievalInspection

                inspection = (
                    RetrievalInspection.model_validate_json(r["inspection_json"])
                    if r["inspection_json"]
                    else None
                )
                validation = json.loads(r["validation_json"]) if r["validation_json"] else None
                messages.append(
                    MessageRecord(
                        message_id=r["message_id"],
                        conversation_id=r["conversation_id"],
                        role=r["role"],
                        content=r["content"],
                        created_at=r["created_at"],
                        sources=sources,
                        inspection=inspection,
                        feedback=r["feedback"],
                        validation_summary=validation,
                    )
                )
            return messages

    def set_message_feedback(self, message_id: str, feedback: int) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "UPDATE messages SET feedback = ? WHERE message_id = ?",
                (feedback, message_id),
            )
            return cur.rowcount > 0

    # --- Configuration & Hardware Profiles ---

    def set_config(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        serialized = json.dumps(value)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO application_configuration (configuration_id, configuration_key, configuration_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(configuration_key) DO UPDATE SET
                    configuration_value=excluded.configuration_value,
                    updated_at=excluded.updated_at
                """,
                (new_id("cfg"), key, serialized, now),
            )

    def get_all_config(self) -> dict[str, Any]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT configuration_key, configuration_value FROM application_configuration").fetchall()
            out: dict[str, Any] = {}
            for r in rows:
                try:
                    out[r["configuration_key"]] = json.loads(r["configuration_value"])
                except json.JSONDecodeError:
                    out[r["configuration_key"]] = r["configuration_value"]
            return out

    def save_hardware_profile(self, profile: HardwareProfileRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO hardware_profiles (
                    hardware_profile_id, cpu_model, total_ram, gpu_model, total_vram,
                    selected_backend, inference_device, embedding_device, reranker_device, last_detected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(hardware_profile_id) DO UPDATE SET
                    cpu_model=excluded.cpu_model,
                    total_ram=excluded.total_ram,
                    gpu_model=excluded.gpu_model,
                    total_vram=excluded.total_vram,
                    selected_backend=excluded.selected_backend,
                    inference_device=excluded.inference_device,
                    embedding_device=excluded.embedding_device,
                    reranker_device=excluded.reranker_device,
                    last_detected_at=excluded.last_detected_at
                """,
                (
                    profile.hardware_profile_id,
                    profile.cpu_model,
                    profile.total_ram,
                    profile.gpu_model,
                    profile.total_vram,
                    profile.selected_backend,
                    profile.inference_device,
                    profile.embedding_device,
                    profile.reranker_device,
                    profile.last_detected_at,
                ),
            )

    def get_latest_hardware_profile(self) -> HardwareProfileRecord | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM hardware_profiles ORDER BY last_detected_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            return HardwareProfileRecord(**dict(row))

    # --- Evaluation & Benchmarks ---

    def save_test_case(self, case: EvaluationTestCase) -> EvaluationTestCase:
        cid = case.case_id or new_id("tc")
        stored = case.model_copy(update={"case_id": cid})
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_test_cases (
                    case_id, question, expected_answer, expected_document, expected_page_or_section,
                    relevant_supporting_text, category, expect_insufficient_evidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    question=excluded.question,
                    expected_answer=excluded.expected_answer,
                    expected_document=excluded.expected_document,
                    expected_page_or_section=excluded.expected_page_or_section,
                    relevant_supporting_text=excluded.relevant_supporting_text,
                    category=excluded.category,
                    expect_insufficient_evidence=excluded.expect_insufficient_evidence
                """,
                (
                    cid, stored.question, stored.expected_answer, stored.expected_document,
                    stored.expected_page_or_section, stored.relevant_supporting_text,
                    stored.category, 1 if stored.expect_insufficient_evidence else 0, utc_now_iso(),
                ),
            )
        return stored

    def list_test_cases(self) -> list[EvaluationTestCase]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT * FROM evaluation_test_cases ORDER BY created_at DESC").fetchall()
            return [
                EvaluationTestCase(
                    case_id=r["case_id"],
                    question=r["question"],
                    expected_answer=r["expected_answer"],
                    expected_document=r["expected_document"],
                    expected_page_or_section=r["expected_page_or_section"],
                    relevant_supporting_text=r["relevant_supporting_text"],
                    category=r["category"],
                    expect_insufficient_evidence=bool(r["expect_insufficient_evidence"]),
                )
                for r in rows
            ]

    def delete_test_case(self, case_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM evaluation_test_cases WHERE case_id = ?", (case_id,))
            return cur.rowcount > 0

    def save_evaluation_report(self, report: EvaluationReport) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO evaluation_reports (report_id, created_at, report_json) VALUES (?, ?, ?)",
                (report.report_id, report.created_at, report.model_dump_json()),
            )

    def list_evaluation_reports(self, limit: int = 20) -> list[EvaluationReport]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT report_json FROM evaluation_reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [EvaluationReport.model_validate_json(r["report_json"]) for r in rows]

    def save_benchmark_result(self, result: BenchmarkResult) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO benchmark_results (benchmark_id, created_at, benchmark_json) VALUES (?, ?, ?)",
                (result.benchmark_id, result.created_at, result.model_dump_json()),
            )

    def list_benchmark_results(self, limit: int = 20) -> list[BenchmarkResult]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT benchmark_json FROM benchmark_results ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [BenchmarkResult.model_validate_json(r["benchmark_json"]) for r in rows]

    # --- Row mappers ---

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_hash=row["file_hash"],
            file_path=row["file_path"],
            file_type=row["file_type"],
            file_size_bytes=row["file_size_bytes"],
            uploaded_at=row["uploaded_at"],
            processing_status=row["processing_status"],
            processing_error=row["processing_error"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            embedding_model=row["embedding_model"],
            indexing_status=row["indexing_status"],
            ocr_used=bool(row["ocr_used"]),
            ocr_confidence=row["ocr_confidence"],
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            chunk_text=row["chunk_text"],
            heading=row["heading"],
            section=row["section"],
            page_number=row["page_number"],
            page_end=row["page_end"],
            sequence_number=row["sequence_number"],
            parent_chunk_id=row["parent_chunk_id"],
            is_parent=bool(row["is_parent"]),
            embedding_model=row["embedding_model"],
            source_filename=row["source_filename"],
            file_hash=row["file_hash"],
            token_count=row["token_count"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

