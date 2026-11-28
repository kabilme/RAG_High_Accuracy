"""DOCX and legacy DOC document parsers preserving headings, paragraphs, and tables."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

from docx import Document as DocxDocument
from docx.document import Document as _DocxType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.app.ingestion import ExtractedBlock, ExtractedDocument


def _iter_block_items(parent: _DocxType):
    parent_elm = parent.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


class DocxLoader:
    """Extracts structured headings, paragraphs, tables, and metadata from DOCX and DOC files."""

    def load(self, file_path: Path, filename: str, file_type: str = "docx") -> ExtractedDocument:
        if file_type == "doc":
            return self._load_legacy_doc(file_path, filename)

        try:
            doc = DocxDocument(str(file_path))
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted DOCX '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        current_heading = ""
        current_section = ""
        buffer: list[str] = []
        virtual_page = 1
        char_budget = 0

        core = doc.core_properties
        meta = {
            k: str(v)
            for k, v in {
                "title": core.title,
                "author": core.author,
                "subject": core.subject,
            }.items()
            if v
        }

        for item in _iter_block_items(doc):
            if isinstance(item, Paragraph):
                text = item.text.strip()
                # Check explicit page break runs
                if any(br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page"
                       for br in item._element.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br")):
                    if buffer:
                        blocks.append(
                            ExtractedBlock(
                                text="\n\n".join(buffer),
                                page_number=virtual_page,
                                heading=current_heading,
                                section=current_section or current_heading or "Body",
                            )
                        )
                        buffer.clear()
                    virtual_page += 1
                    char_budget = 0

                if not text:
                    continue

                style_name = (item.style.name or "") if item.style else ""
                if style_name.lower().startswith("heading"):
                    if buffer:
                        blocks.append(
                            ExtractedBlock(
                                text="\n\n".join(buffer),
                                page_number=virtual_page,
                                heading=current_heading,
                                section=current_section or current_heading or "Body",
                            )
                        )
                        buffer.clear()
                    current_heading = text
                    if "1" in style_name or not current_section:
                        current_section = text
                    buffer.append(f"## {text}")
                else:
                    buffer.append(text)
                    char_budget += len(text)
                    if char_budget >= 2800:
                        blocks.append(
                            ExtractedBlock(
                                text="\n\n".join(buffer),
                                page_number=virtual_page,
                                heading=current_heading,
                                section=current_section or current_heading or "Body",
                            )
                        )
                        buffer.clear()
                        virtual_page += 1
                        char_budget = 0

            elif isinstance(item, Table):
                if buffer:
                    blocks.append(
                        ExtractedBlock(
                            text="\n\n".join(buffer),
                            page_number=virtual_page,
                            heading=current_heading,
                            section=current_section or current_heading or "Body",
                        )
                    )
                    buffer.clear()
                rows: list[list[str]] = []
                for row in item.rows:
                    cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                    if any(cells):
                        rows.append(cells)
                if rows:
                    col_count = max(len(r) for r in rows)
                    padded = [r + [""] * (col_count - len(r)) for r in rows]
                    header = "| " + " | ".join(padded[0]) + " |"
                    sep = "| " + " | ".join(["---"] * col_count) + " |"
                    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
                    blocks.append(
                        ExtractedBlock(
                            text="\n".join([header, sep, *body]),
                            page_number=virtual_page,
                            heading=current_heading,
                            section=current_section or current_heading or "Table",
                            block_type="table",
                        )
                    )

        if buffer:
            blocks.append(
                ExtractedBlock(
                    text="\n\n".join(buffer),
                    page_number=virtual_page,
                    heading=current_heading,
                    section=current_section or current_heading or "Body",
                )
            )

        return ExtractedDocument(
            filename=filename,
            file_type="docx",
            page_count=max(1, virtual_page),
            blocks=blocks,
            metadata=meta,
        )

    def _load_legacy_doc(self, file_path: Path, filename: str) -> ExtractedDocument:
        """Best-effort local extraction for legacy .doc (RTF, plain text, or binary text runs)."""
        raw = file_path.read_bytes()
        warnings: list[str] = []
        text = ""

        if raw.lstrip().startswith(b"{\\rtf"):
            decoded = raw.decode("latin-1", errors="ignore")
            decoded = re.sub(r"\\par[d]?", "\n", decoded)
            decoded = re.sub(r"\\[a-zA-Z]+-?\d*\s?", "", decoded)
            decoded = re.sub(r"[{}]", "", decoded)
            text = decoded.strip()
        elif b"\x00" not in raw[:512]:
            text = raw.decode("utf-8", errors="ignore").strip()
        else:
            # Extract readable ASCII/UTF-16LE sequences from OLE2 binary stream
            utf16_runs = re.findall(rb"(?:[ -~\r\n\t]\x00){8,}", raw)
            ascii_runs = re.findall(rb"[A-Za-z0-9 ,.;:!?()'\"/\-\n]{20,}", raw)
            parts = [r.decode("utf-16-le", errors="ignore") for r in utf16_runs]
            if not parts:
                parts = [r.decode("latin-1", errors="ignore") for r in ascii_runs]
            text = "\n\n".join(p.strip() for p in parts if p.strip())
            warnings.append(
                "Legacy binary .doc extracted via raw stream scan; convert to .docx for optimal layout fidelity."
            )

        if not text:
            raise ValueError(
                f"Could not extract readable text from legacy .doc file '{filename}'."
            )

        return ExtractedDocument(
            filename=filename,
            file_type="doc",
            page_count=1,
            blocks=[ExtractedBlock(text=text, page_number=1, section="Document Body")],
            warnings=warnings,
        )

