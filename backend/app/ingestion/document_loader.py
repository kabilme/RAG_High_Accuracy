"""Extensible unified document loader dispatching by normalized format."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from backend.app.config import AppSettings
from backend.app.ingestion import ExtractedDocument
from backend.app.ingestion.docx_loader import DocxLoader
from backend.app.ingestion.excel_loader import ExcelLoader
from backend.app.ingestion.ocr_processor import OCRProcessor
from backend.app.ingestion.pdf_loader import PDFLoader
from backend.app.ingestion.pptx_loader import PptxLoader
from backend.app.ingestion.text_cleaner import TextCleaner
from backend.app.ingestion.text_loaders import TextLoaders

LoaderFn = Callable[[Path, str], ExtractedDocument]


class DocumentLoader:
    """Routes uploaded files to format-specific parsers and normalizes extracted text."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.ocr_processor = OCRProcessor()
        self.pdf_loader = PDFLoader(
            ocr_processor=self.ocr_processor,
            ocr_enabled=settings.ocr_enabled,
            ocr_min_chars_per_page=settings.ocr_min_chars_per_page,
        )
        self.docx_loader = DocxLoader()
        self.excel_loader = ExcelLoader()
        self.pptx_loader = PptxLoader()
        self.text_loaders = TextLoaders()
        self.cleaner = TextCleaner()

        self._registry: dict[str, LoaderFn] = {
            "pdf": self.pdf_loader.load,
            "docx": lambda p, fn: self.docx_loader.load(p, fn, file_type="docx"),
            "doc": lambda p, fn: self.docx_loader.load(p, fn, file_type="doc"),
            "txt": self.text_loaders.load_txt,
            "markdown": self.text_loaders.load_markdown,
            "csv": self.excel_loader.load_csv,
            "xlsx": self.excel_loader.load_xlsx,
            "pptx": self.pptx_loader.load,
            "html": self.text_loaders.load_html,
            "json": self.text_loaders.load_json,
        }

    def register_loader(self, file_type: str, fn: LoaderFn) -> None:
        """Allow registering additional document parsers without modifying core pipeline."""
        self._registry[file_type.lower()] = fn

    def load_and_clean(self, file_path: Path, filename: str, file_type: str) -> ExtractedDocument:
        loader = self._registry.get(file_type.lower())
        if loader is None:
            raise ValueError(f"No document loader registered for format '{file_type}'.")
        # Sync dynamic OCR setting in case updated via admin UI
        self.pdf_loader.ocr_enabled = self.settings.ocr_enabled
        extracted = loader(file_path, filename)
        return self.cleaner.clean_document(extracted)

