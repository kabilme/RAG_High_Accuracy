"""Tests for SQLite persistence, atomic deletion across Qdrant/BM25, and controlled re-indexing."""

from __future__ import annotations

from pathlib import Path

from backend.app.container import AppContainer


def test_document_lifecycle_duplicate_skip_update_and_delete(
    test_container: AppContainer,
    sample_files: dict[str, Path],
) -> None:
    content = sample_files["txt"].read_bytes()
    doc1, job1, dup1 = test_container.document_service.submit_upload("Notes.txt", content, background=False)
    assert dup1 is False
    assert job1.status == "completed"
    assert test_container.vector_store.count_vectors() > 0
    assert test_container.bm25.count() > 0

    # Duplicate upload with identical SHA-256 skips reprocessing
    doc2, job2, dup2 = test_container.document_service.submit_upload("Notes_Copy.txt", content, background=False)
    assert dup2 is True
    assert job2.status == "skipped_duplicate"
    assert doc2.document_id == doc1.document_id

    # Changed file with same filename replaces obsolete vectors cleanly
    new_content = b"Project Horizon updated kickoff date is 2026-09-01 in Chennai."
    doc3, job3, dup3 = test_container.document_service.submit_upload("Notes.txt", new_content, background=False)
    assert dup3 is False
    assert job3.status == "completed"
    assert doc3.document_id != doc1.document_id
    assert test_container.db.get_document(doc1.document_id) is None

    # Deleting document purges SQLite, Qdrant vectors, BM25, and disk files
    assert test_container.document_service.delete_document(doc3.document_id) is True
    assert test_container.db.get_document(doc3.document_id) is None
    assert test_container.db.get_document_chunks(doc3.document_id) == []
    assert test_container.vector_store.count_vectors() == 0
    assert test_container.bm25.count() == 0


def test_controlled_reindexing(
    test_container: AppContainer,
    sample_files: dict[str, Path],
) -> None:
    doc, job, _ = test_container.document_service.submit_upload(
        "Runbook.md", sample_files["md"].read_bytes(), background=False
    )
    assert job.status == "completed"
    summary = test_container.document_service.reindex_all()
    assert summary["reindexed"] == 1
    assert summary["failed"] == 0
    assert test_container.vector_store.count_vectors() >= 1

