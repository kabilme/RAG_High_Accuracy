"""PowerPoint (.pptx) loader preserving slide numbers, titles, tables, and speaker notes."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from backend.app.ingestion import ExtractedBlock, ExtractedDocument


class PptxLoader:
    """Extracts text, tables, and speaker notes slide-by-slide from PPTX presentations."""

    def load(self, file_path: Path, filename: str) -> ExtractedDocument:
        try:
            prs = Presentation(str(file_path))
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted PPTX '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        slides = list(prs.slides)

        for idx, slide in enumerate(slides, start=1):
            slide_title = ""
            if slide.shapes.title and slide.shapes.title.text:
                slide_title = slide.shapes.title.text.strip()

            body_parts: list[str] = []
            if slide_title:
                body_parts.append(f"## {slide_title}")

            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = "\n".join(
                        p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()
                    ).strip()
                    if txt and txt != slide_title:
                        body_parts.append(txt)
                if shape.has_table:
                    rows: list[list[str]] = []
                    for row in shape.table.rows:
                        cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                        if any(cells):
                            rows.append(cells)
                    if rows:
                        cols = max(len(r) for r in rows)
                        padded = [r + [""] * (cols - len(r)) for r in rows]
                        tbl = [
                            "| " + " | ".join(padded[0]) + " |",
                            "| " + " | ".join(["---"] * cols) + " |",
                            *["| " + " | ".join(r) + " |" for r in padded[1:]],
                        ]
                        body_parts.append("\n".join(tbl))

            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    body_parts.append(f"Speaker Notes: {notes}")

            combined = "\n\n".join(body_parts).strip()
            if combined:
                blocks.append(
                    ExtractedBlock(
                        text=combined,
                        page_number=idx,
                        heading=slide_title or f"Slide {idx}",
                        section=slide_title or f"Slide {idx}",
                        block_type="paragraph",
                        metadata={"slide_number": idx},
                    )
                )

        return ExtractedDocument(
            filename=filename,
            file_type="pptx",
            page_count=max(1, len(slides)),
            blocks=blocks,
        )

