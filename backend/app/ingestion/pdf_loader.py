"""PDF parser using PyMuPDF with layout-based headings, tables, scanned detection, and OCR."""

from __future__ import annotations

import logging
import statistics
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from backend.app.ingestion import ExtractedBlock, ExtractedDocument
from backend.app.ingestion.ocr_processor import OCRProcessor

logger = logging.getLogger(__name__)


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for r in rows:
        cells = [str(c or "").replace("\n", " ").strip() for c in r]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


class PDFLoader:
    """Extracts text, headings, tables, and page numbers from PDFs, with OCR for scanned pages."""

    def __init__(
        self,
        ocr_processor: OCRProcessor | None = None,
        ocr_enabled: bool = True,
        ocr_min_chars_per_page: int = 40,
    ) -> None:
        self.ocr_processor = ocr_processor or OCRProcessor()
        self.ocr_enabled = ocr_enabled
        self.ocr_min_chars_per_page = ocr_min_chars_per_page

    def load(self, file_path: Path, filename: str) -> ExtractedDocument:
        try:
            pdf = fitz.open(str(file_path))
        except Exception as exc:
            raise ValueError(f"Malformed or unreadable PDF '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        scanned_pages: list[int] = []
        ocr_confidences: list[float] = []
        warnings: list[str] = []
        ocr_any = False

        try:
            if pdf.needs_pass:
                raise ValueError(f"PDF '{filename}' is encrypted and requires a password.")

            page_count = len(pdf)
            raw_meta = pdf.metadata or {}
            doc_meta = {
                k: v for k, v in raw_meta.items() if isinstance(v, str) and v.strip()
            }

            # Estimate body font size from first up to 10 pages to infer headings
            font_sizes: list[float] = []
            for p_idx in range(min(page_count, 10)):
                p_dict = pdf[p_idx].get_text("dict")
                for b in p_dict.get("blocks", []):
                    for line in b.get("lines", []):
                        for span in line.get("spans", []):
                            if span.get("text", "").strip():
                                font_sizes.append(float(span.get("size", 11.0)))
            body_font = statistics.median(font_sizes) if font_sizes else 11.0

            current_heading = ""
            current_section = ""

            for p_idx in range(page_count):
                page = pdf[p_idx]
                page_num = p_idx + 1
                plain_text = (page.get_text("text") or "").strip()
                has_images = len(page.get_images(full=False)) > 0

                # Scanned page detection
                if len(plain_text) < self.ocr_min_chars_per_page and (has_images or len(plain_text) == 0):
                    scanned_pages.append(page_num)
                    if self.ocr_enabled:
                        pix = page.get_pixmap(dpi=200)
                        ocr_res = self.ocr_processor.ocr_image_bytes(pix.tobytes("png"), page_num)
                        if ocr_res.success and ocr_res.text:
                            ocr_any = True
                            if ocr_res.confidence is not None:
                                ocr_confidences.append(ocr_res.confidence)
                            blocks.append(
                                ExtractedBlock(
                                    text=ocr_res.text,
                                    page_number=page_num,
                                    heading=current_heading,
                                    section=current_section or f"Page {page_num} (OCR)",
                                    block_type="ocr_page",
                                    ocr_used=True,
                                    ocr_confidence=ocr_res.confidence,
                                )
                            )
                        else:
                            warnings.append(
                                f"Page {page_num} appears scanned; OCR failed: {ocr_res.error or 'no text'}"
                            )
                    else:
                        warnings.append(f"Page {page_num} appears scanned and OCR is disabled.")
                    if len(plain_text) < self.ocr_min_chars_per_page:
                        continue

                # Extract tables on this page via PyMuPDF find_tables when available
                table_bboxes: list[fitz.Rect] = []
                try:
                    tabs = page.find_tables()
                    for t in getattr(tabs, "tables", []):
                        md_tbl = _table_to_markdown(t.extract())
                        if md_tbl:
                            table_bboxes.append(fitz.Rect(t.bbox))
                            blocks.append(
                                ExtractedBlock(
                                    text=md_tbl,
                                    page_number=page_num,
                                    heading=current_heading,
                                    section=current_section or current_heading or f"Page {page_num}",
                                    block_type="table",
                                )
                            )
                except Exception:
                    pass

                # Extract layout text blocks, inferring headings by font size / bold flags
                page_dict = page.get_text("dict")
                page_paragraphs: list[str] = []

                for b in page_dict.get("blocks", []):
                    if b.get("type", 0) != 0:
                        continue
                    b_rect = fitz.Rect(b["bbox"])
                    # Skip lines that belong to already-extracted table bboxes
                    if any(b_rect.intersects(tb) and (b_rect & tb).get_area() > 0.6 * max(b_rect.get_area(), 1.0) for tb in table_bboxes):
                        continue

                    block_lines: list[str] = []
                    block_sizes: list[float] = []
                    is_bold = True
                    for line in b.get("lines", []):
                        line_txt = ""
                        for span in line.get("spans", []):
                            stxt = span.get("text", "")
                            if stxt.strip():
                                block_sizes.append(float(span.get("size", body_font)))
                                flags = int(span.get("flags", 0))
                                font_name = str(span.get("font", "")).lower()
                                if not ((flags & 16) or "bold" in font_name):
                                    is_bold = False
                            line_txt += stxt
                        if line_txt.strip():
                            block_lines.append(line_txt.strip())

                    block_text = " ".join(block_lines).strip()
                    if not block_text:
                        continue

                    avg_size = sum(block_sizes) / len(block_sizes) if block_sizes else body_font
                    looks_like_heading = (
                        len(block_text) <= 140
                        and len(block_lines) <= 3
                        and (avg_size >= body_font * 1.15 or (is_bold and avg_size >= body_font * 0.98 and not block_text.endswith(".")))
                    )
                    if looks_like_heading:
                        if page_paragraphs:
                            blocks.append(
                                ExtractedBlock(
                                    text="\n\n".join(page_paragraphs),
                                    page_number=page_num,
                                    heading=current_heading,
                                    section=current_section or current_heading or f"Page {page_num}",
                                    block_type="paragraph",
                                )
                            )
                            page_paragraphs.clear()
                        current_heading = block_text
                        if avg_size >= body_font * 1.3 or not current_section:
                            current_section = block_text
                        page_paragraphs.append(f"## {block_text}")
                    else:
                        page_paragraphs.append(block_text)

                if page_paragraphs:
                    blocks.append(
                        ExtractedBlock(
                            text="\n\n".join(page_paragraphs),
                            page_number=page_num,
                            heading=current_heading,
                            section=current_section or current_heading or f"Page {page_num}",
                            block_type="paragraph",
                        )
                    )

            avg_ocr_conf = (
                round(sum(ocr_confidences) / len(ocr_confidences), 4)
                if ocr_confidences
                else None
            )
            if scanned_pages and not blocks:
                raise ValueError(
                    f"Scanned PDF '{filename}' could not be read (pages {scanned_pages}); "
                    + ("; ".join(warnings) if warnings else "no extractable text.")
                )

            return ExtractedDocument(
                filename=filename,
                file_type="pdf",
                page_count=page_count,
                blocks=blocks,
                metadata=doc_meta,
                ocr_used=ocr_any,
                ocr_confidence=avg_ocr_conf,
                scanned_pages=scanned_pages,
                warnings=warnings,
            )
        finally:
            pdf.close()
