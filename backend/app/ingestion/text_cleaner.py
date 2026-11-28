"""Document text cleaning and normalization preserving source fidelity."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from backend.app.ingestion import ExtractedBlock, ExtractedDocument


class DocumentCorruptedOrEmptyError(ValueError):
    """Raised when a document yields no usable extractable text."""


class TextCleaner:
    """Normalizes encoding, whitespace, and recurring page header/footer artifacts."""

    @staticmethod
    def normalize_text(text: str) -> str:
        if not text:
            return ""
        # Unicode normalization and control character cleanup (preserve \n and \t)
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # Heal hyphenated line breaks typical of PDF column wrapping
        text = re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)

        # Normalize horizontal whitespace line-by-line while preserving Markdown tables & breaks
        cleaned_lines: list[str] = []
        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                cleaned_lines.append(stripped)
            else:
                cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())

        joined = "\n".join(cleaned_lines)
        # Collapse 3+ consecutive newlines down to 2
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()

    def clean_document(self, doc: ExtractedDocument) -> ExtractedDocument:
        """Normalize every block and remove repeated page header/footer noise across multi-page docs."""
        if not doc.blocks:
            raise DocumentCorruptedOrEmptyError(
                f"Document '{doc.filename}' contains no extractable text."
            )

        # Detect repeated top/bottom lines across >= 3 pages (common PDF running headers/footers)
        repeated_noise: set[str] = set()
        if doc.page_count >= 3:
            edge_lines: Counter[str] = Counter()
            pages_seen: dict[int, list[str]] = {}
            for blk in doc.blocks:
                lines = [ln.strip() for ln in blk.text.splitlines() if ln.strip()]
                if not lines:
                    continue
                pages_seen.setdefault(blk.page_number, []).extend(lines)

            for _, plines in pages_seen.items():
                candidates = set(plines[:2] + plines[-2:])
                for c in candidates:
                    if 4 <= len(c) <= 90 and not c.startswith("|"):
                        edge_lines[c] += 1

            threshold = max(3, int(len(pages_seen) * 0.6))
            for line, count in edge_lines.items():
                if count >= threshold and not re.match(r"^#+\s", line):
                    repeated_noise.add(line)
        # Also remove pure "Page N of M" noise lines
        page_num_pat = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?$", re.IGNORECASE)

        cleaned_blocks: list[ExtractedBlock] = []
        for blk in doc.blocks:
            raw_lines = blk.text.splitlines()
            filtered = [
                ln for ln in raw_lines
                if ln.strip() not in repeated_noise and not page_num_pat.match(ln.strip())
            ]
            norm = self.normalize_text("\n".join(filtered))
            if not norm:
                continue
            cleaned_blocks.append(
                ExtractedBlock(
                    text=norm,
                    page_number=blk.page_number,
                    heading=self.normalize_text(blk.heading),
                    section=self.normalize_text(blk.section),
                    block_type=blk.block_type,
                    ocr_used=blk.ocr_used,
                    ocr_confidence=blk.ocr_confidence,
                    metadata=blk.metadata,
                )
            )

        if not cleaned_blocks:
            raise DocumentCorruptedOrEmptyError(
                f"Document '{doc.filename}' produced no readable content after cleaning."
            )

        doc.blocks = cleaned_blocks
        return doc

