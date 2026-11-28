"""CLI tool for batch offline indexing of local documents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.container import AppContainer
from backend.app.utils.file_validation import SUPPORTED_EXTENSIONS


def main() -> int:
    parser = argparse.ArgumentParser(description="Index local files or folders into the RAG knowledge base.")
    parser.add_argument("paths", nargs="+", help="File or directory paths to ingest.")
    args = parser.parse_args()

    container = AppContainer()
    container.startup(load_models=False)
    container.embedding_service.ensure_loaded()

    files_to_ingest: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_file():
            files_to_ingest.append(p)
        elif p.is_dir():
            for child in p.rglob("*"):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files_to_ingest.append(child)

    print(f"Found {len(files_to_ingest)} supported file(s) to index.")
    for fp in files_to_ingest:
        try:
            doc, job, dup = container.document_service.submit_upload(
                filename=fp.name,
                content=fp.read_bytes(),
                background=False,
            )
            tag = "DUPLICATE_SKIPPED" if dup else job.status.upper()
            print(f"[{tag}] {fp.name} -> doc_id={doc.document_id} chunks={doc.chunk_count} ({job.message})")
        except Exception as exc:
            print(f"[ERROR] {fp.name}: {exc}")

    container.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

