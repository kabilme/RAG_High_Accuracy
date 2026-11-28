"""Loaders for TXT, Markdown, HTML, and JSON documents."""

from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

from backend.app.ingestion import ExtractedBlock, ExtractedDocument


def _read_text_with_fallback(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


class TextLoaders:
    """Extracts structured sections from plain text, Markdown, HTML, and JSON."""

    def load_txt(self, file_path: Path, filename: str) -> ExtractedDocument:
        text = _read_text_with_fallback(file_path).strip()
        if not text:
            return ExtractedDocument(filename=filename, file_type="txt", page_count=1, blocks=[])

        # Split large text files into logical ~3000 char virtual pages at paragraph boundaries
        paragraphs = re.split(r"\n{2,}", text)
        blocks: list[ExtractedBlock] = []
        buf: list[str] = []
        buf_len = 0
        page = 1
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            buf.append(p)
            buf_len += len(p)
            if buf_len >= 2800:
                blocks.append(
                    ExtractedBlock(text="\n\n".join(buf), page_number=page, section=f"Part {page}")
                )
                buf.clear()
                buf_len = 0
                page += 1
        if buf:
            blocks.append(
                ExtractedBlock(text="\n\n".join(buf), page_number=page, section=f"Part {page}")
            )
        return ExtractedDocument(
            filename=filename,
            file_type="txt",
            page_count=max(1, page),
            blocks=blocks,
        )

    def load_markdown(self, file_path: Path, filename: str) -> ExtractedDocument:
        text = _read_text_with_fallback(file_path).strip()
        if not text:
            return ExtractedDocument(filename=filename, file_type="markdown", page_count=1, blocks=[])

        lines = text.splitlines()
        blocks: list[ExtractedBlock] = []
        heading_stack: list[str] = []
        current_heading = ""
        current_section = ""
        buf: list[str] = []
        in_code = False

        for line in lines:
            if line.strip().startswith("```"):
                in_code = not in_code
                buf.append(line)
                continue
            if not in_code:
                m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
                if m:
                    if buf:
                        blocks.append(
                            ExtractedBlock(
                                text="\n".join(buf).strip(),
                                page_number=1,
                                heading=current_heading,
                                section=current_section or current_heading or "Overview",
                            )
                        )
                        buf.clear()
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    heading_stack = heading_stack[: level - 1]
                    heading_stack.append(title)
                    current_heading = title
                    current_section = " > ".join(heading_stack)
                    buf.append(line)
                    continue
            buf.append(line)

        if buf:
            blocks.append(
                ExtractedBlock(
                    text="\n".join(buf).strip(),
                    page_number=1,
                    heading=current_heading,
                    section=current_section or current_heading or "Overview",
                )
            )
        return ExtractedDocument(
            filename=filename,
            file_type="markdown",
            page_count=1,
            blocks=[b for b in blocks if b.text],
        )

    def load_html(self, file_path: Path, filename: str) -> ExtractedDocument:
        raw = _read_text_with_fallback(file_path)
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        title = soup.title.get_text(strip=True) if soup.title else ""
        blocks: list[ExtractedBlock] = []
        current_heading = title
        current_section = title or "Document"
        buf: list[str] = []

        body = soup.body or soup
        for elem in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre"], recursive=True):
            # Avoid nested table/p duplication
            if elem.name != "table" and elem.find_parent("table") is not None:
                continue
            if elem.name in {"h1", "h2", "h3", "h4"}:
                if buf:
                    blocks.append(
                        ExtractedBlock(
                            text="\n\n".join(buf),
                            page_number=1,
                            heading=current_heading,
                            section=current_section,
                        )
                    )
                    buf.clear()
                htxt = elem.get_text(" ", strip=True)
                if htxt:
                    current_heading = htxt
                    if elem.name in {"h1", "h2"} or not current_section:
                        current_section = htxt
                    buf.append(f"## {htxt}")
            elif elem.name == "table":
                if buf:
                    blocks.append(
                        ExtractedBlock(
                            text="\n\n".join(buf),
                            page_number=1,
                            heading=current_heading,
                            section=current_section,
                        )
                    )
                    buf.clear()
                rows: list[list[str]] = []
                for tr in elem.find_all("tr"):
                    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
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
                    blocks.append(
                        ExtractedBlock(
                            text="\n".join(tbl),
                            page_number=1,
                            heading=current_heading,
                            section=current_section,
                            block_type="table",
                        )
                    )
            else:
                txt = elem.get_text(" ", strip=True)
                if txt:
                    prefix = "- " if elem.name == "li" else ""
                    buf.append(f"{prefix}{txt}")

        if buf:
            blocks.append(
                ExtractedBlock(
                    text="\n\n".join(buf),
                    page_number=1,
                    heading=current_heading,
                    section=current_section,
                )
            )
        return ExtractedDocument(
            filename=filename,
            file_type="html",
            page_count=1,
            blocks=blocks,
            metadata={"title": title} if title else {},
        )

    def load_json(self, file_path: Path, filename: str) -> ExtractedDocument:
        raw = _read_text_with_fallback(file_path).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        if isinstance(data, list):
            # Group records in readable structured blocks
            for idx in range(0, len(data), 10):
                batch = data[idx : idx + 10]
                text = json.dumps(batch, indent=2, ensure_ascii=False)
                blocks.append(
                    ExtractedBlock(
                        text=text,
                        page_number=(idx // 10) + 1,
                        heading=f"Records {idx + 1}–{idx + len(batch)}",
                        section="JSON Array",
                    )
                )
        elif isinstance(data, dict):
            for idx, (k, v) in enumerate(data.items(), start=1):
                formatted = json.dumps(v, indent=2, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                blocks.append(
                    ExtractedBlock(
                        text=f"## {k}\n{formatted}",
                        page_number=1,
                        heading=str(k),
                        section=str(k),
                    )
                )
        else:
            blocks.append(ExtractedBlock(text=str(data), page_number=1, section="Value"))

        return ExtractedDocument(
            filename=filename,
            file_type="json",
            page_count=max(1, len({b.page_number for b in blocks})),
            blocks=blocks,
        )

