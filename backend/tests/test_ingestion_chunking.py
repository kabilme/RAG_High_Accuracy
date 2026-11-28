"""Tests for multi-format document parsing, scanned OCR, cleaning, and hierarchical chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.config import AppSettings
from backend.app.ingestion.chunking import StructureAwareChunker
from backend.app.ingestion.document_loader import DocumentLoader
from backend.app.ingestion.text_cleaner import DocumentCorruptedOrEmptyError
from backend.app.utils.file_validation import FileValidationError, validate_upload_bytes


def test_all_supported_formats_extract_accurately(isolated_settings: AppSettings, sample_files: dict[str, Path]) -> None:
    loader = DocumentLoader(isolated_settings)

    pdf_doc = loader.load_and_clean(sample_files["pdf"], "Employee_Handbook.pdf", "pdf")
    assert pdf_doc.page_count == 2
    assert any("22 days" in b.text for b in pdf_doc.blocks)
    assert any(b.page_number == 2 and "WireGuard" in b.text for b in pdf_doc.blocks)

    docx_doc = loader.load_and_clean(sample_files["docx"], "Architecture_Guide.docx", "docx")
    assert any("SHA-256" in b.text for b in docx_doc.blocks)
    assert any("FastAPI Backend" in b.text and "|" in b.text for b in docx_doc.blocks)

    xlsx_doc = loader.load_and_clean(sample_files["xlsx"], "Quarterly_Metrics.xlsx", "xlsx")
    assert any("168500" in b.text and "Q2-2026" in b.text for b in xlsx_doc.blocks)

    pptx_doc = loader.load_and_clean(sample_files["pptx"], "Product_Brief.pptx", "pptx")
    assert any("SKU-ORION-9X" in b.text and "64 TOPS" in b.text for b in pptx_doc.blocks)

    md_doc = loader.load_and_clean(sample_files["md"], "Runbook.md", "markdown")
    assert any("Backup Procedure" in b.section for b in md_doc.blocks)

    csv_doc = loader.load_and_clean(sample_files["csv"], "Servers.csv", "csv")
    assert any("srv-01" in b.text for b in csv_doc.blocks)

    html_doc = loader.load_and_clean(sample_files["html"], "Notice.html", "html")
    assert any("Sunday 02:00 UTC" in b.text for b in html_doc.blocks)

    json_doc = loader.load_and_clean(sample_files["json"], "Config_Spec.json", "json")
    assert any("CL-770" in b.text for b in json_doc.blocks)

    txt_doc = loader.load_and_clean(sample_files["txt"], "Notes.txt", "txt")
    assert any("2026-04-15" in b.text for b in txt_doc.blocks)


def test_scanned_pdf_detection_and_ocr(isolated_settings: AppSettings, sample_files: dict[str, Path]) -> None:
    loader = DocumentLoader(isolated_settings)
    scanned_doc = loader.load_and_clean(sample_files["scanned_pdf"], "Scanned_Invoice.pdf", "pdf")
    assert scanned_doc.scanned_pages == [1]
    assert scanned_doc.ocr_used is True
    combined = " ".join(b.text for b in scanned_doc.blocks)
    assert "88412" in combined or "4,250" in combined or "Acme" in combined


def test_malformed_and_unsupported_files_fail_safely(isolated_settings: AppSettings, sample_files: dict[str, Path], tmp_path: Path) -> None:
    loader = DocumentLoader(isolated_settings)
    with pytest.raises(ValueError):
        loader.load_and_clean(sample_files["bad_pdf"], "Corrupt.pdf", "pdf")

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(DocumentCorruptedOrEmptyError):
        loader.load_and_clean(empty_txt, "empty.txt", "txt")

    with pytest.raises(FileValidationError):
        validate_upload_bytes("malware.exe", b"MZ\x90\x00")
    with pytest.raises(FileValidationError):
        validate_upload_bytes("../../etc/passwd.txt", b"")
    with pytest.raises(FileValidationError):
        validate_upload_bytes("fake.pdf", b"NOT_A_PDF_HEADER")


def test_structure_aware_parent_child_chunking(isolated_settings: AppSettings, sample_files: dict[str, Path]) -> None:
    loader = DocumentLoader(isolated_settings)
    extracted = loader.load_and_clean(sample_files["docx"], "Architecture_Guide.docx", "docx")
    chunker = StructureAwareChunker(parent_chunk_tokens=450, child_chunk_tokens=160)
    chunks = chunker.chunk_document(extracted, document_id="doc_1", file_hash="abc123", embedding_model="test")

    parents = [c for c in chunks if c.is_parent]
    children = [c for c in chunks if not c.is_parent]
    assert len(parents) >= 1
    assert len(children) >= len(parents)
    parent_ids = {p.chunk_id for p in parents}
    for ch in children:
        assert ch.parent_chunk_id in parent_ids
        assert ch.source_filename == "Architecture_Guide.docx"
    # Table rows should stay together inside table chunk
    assert any("FastAPI Backend" in c.chunk_text and "8000" in c.chunk_text for c in chunks)

