"""Excel (.xlsx) and CSV loaders preserving sheet structure, column headers, and row integrity."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import openpyxl

from backend.app.ingestion import ExtractedBlock, ExtractedDocument


def _rows_to_markdown_chunks(headers: list[str], rows: list[list[str]], rows_per_block: int = 25) -> list[str]:
    if not headers and not rows:
        return []
    col_count = max(len(headers), max((len(r) for r in rows), default=0))
    if col_count == 0:
        return []
    norm_headers = (headers + [f"Col_{i+1}" for i in range(len(headers), col_count)])[:col_count]
    header_line = "| " + " | ".join(norm_headers) + " |"
    sep_line = "| " + " | ".join(["---"] * col_count) + " |"

    blocks: list[str] = []
    if not rows:
        return [f"{header_line}\n{sep_line}"]
    for i in range(0, len(rows), rows_per_block):
        batch = rows[i : i + rows_per_block]
        lines = [header_line, sep_line]
        for r in batch:
            padded = (r + [""] * (col_count - len(r)))[:col_count]
            lines.append("| " + " | ".join(padded) + " |")
        blocks.append("\n".join(lines))
    return blocks


class ExcelLoader:
    """Extracts tabular blocks from XLSX workbooks and CSV files."""

    def load_xlsx(self, file_path: Path, filename: str) -> ExtractedDocument:
        try:
            wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted XLSX '{filename}': {exc}") from exc

        blocks: list[ExtractedBlock] = []
        sheet_names = list(wb.sheetnames)
        try:
            for s_idx, sheet_name in enumerate(sheet_names, start=1):
                ws = wb[sheet_name]
                raw_rows: list[list[str]] = []
                for row in ws.iter_rows(values_only=True):
                    cells = [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]
                    if any(cells):
                        raw_rows.append(cells)
                if not raw_rows:
                    continue
                headers = raw_rows[0]
                data_rows = raw_rows[1:]
                for md_block in _rows_to_markdown_chunks(headers, data_rows, rows_per_block=25):
                    blocks.append(
                        ExtractedBlock(
                            text=f"### Sheet: {sheet_name}\n\n{md_block}",
                            page_number=s_idx,
                            heading=sheet_name,
                            section=f"Sheet: {sheet_name}",
                            block_type="table",
                            metadata={"sheet_name": sheet_name},
                        )
                    )
        finally:
            wb.close()

        return ExtractedDocument(
            filename=filename,
            file_type="xlsx",
            page_count=max(1, len(sheet_names)),
            blocks=blocks,
            metadata={"sheets": sheet_names},
        )

    def load_csv(self, file_path: Path, filename: str) -> ExtractedDocument:
        raw_bytes = file_path.read_bytes()
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw_bytes.decode("utf-8", errors="replace")

        try:
            dialect = csv.Sniffer().sniff(text[:4096])
        except Exception:
            dialect = csv.excel

        reader = csv.reader(io.StringIO(text), dialect)
        raw_rows = [
            [c.replace("\n", " ").strip() for c in r]
            for r in reader
            if any(c.strip() for c in r)
        ]
        blocks: list[ExtractedBlock] = []
        if raw_rows:
            headers = raw_rows[0]
            data_rows = raw_rows[1:]
            for idx, md_block in enumerate(_rows_to_markdown_chunks(headers, data_rows, rows_per_block=30), start=1):
                blocks.append(
                    ExtractedBlock(
                        text=md_block,
                        page_number=idx,
                        heading=filename,
                        section=f"CSV Rows Batch {idx}",
                        block_type="table",
                    )
                )

        return ExtractedDocument(
            filename=filename,
            file_type="csv",
            page_count=max(1, len(blocks)),
            blocks=blocks,
        )

