"""Document ingestion, parsing, OCR, cleaning, and structure-aware chunking."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExtractedBlock:
    """Represents a logical section, paragraph, table, or page block from a document."""

    text: str
    page_number: int = 1
    heading: str = ""
    section: str = ""
    block_type: str = "paragraph"  # paragraph | table | list | heading | ocr_page
    ocr_used: bool = False
    ocr_confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    """Unified output of all document format loaders."""

    filename: str
    file_type: str
    page_count: int
    blocks: list[ExtractedBlock]
    metadata: dict[str, Any] = field(default_factory=dict)
    ocr_used: bool = False
    ocr_confidence: float | None = None
    scanned_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

