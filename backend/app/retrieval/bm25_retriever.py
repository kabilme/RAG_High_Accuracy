"""Persistent BM25 sparse keyword retriever preserving technical terms, codes, numbers, and dates."""

from __future__ import annotations

import logging
import pickle
import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.app.database.schemas import ChunkRecord

logger = logging.getLogger(__name__)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving exact product codes, numbers, dates, and split sub-tokens."""
    if not text:
        return []
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_./:][A-Za-z0-9]+)*", text)
    tokens: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        tokens.append(low)
        # Also index sub-components of hyphenated/slashed identifiers for partial code matching
        if any(sep in low for sep in ("-", "_", "/", ":")):
            parts = [p for p in re.split(r"[-_/:]+", low) if len(p) >= 2]
            tokens.extend(parts)
    return tokens


class BM25Retriever:
    """Thread-safe persistent BM25 keyword search engine."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.index_dir / "bm25_index.pkl"
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._vocab: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.index_file.exists():
            return
        try:
            with self.index_file.open("rb") as f:
                data = pickle.load(f)
            self._records = data.get("records", [])
            self._corpus_tokens = data.get("corpus_tokens", [])
            self._rebuild_bm25_object()
        except Exception as exc:
            logger.warning("Could not load persisted BM25 index (%s); starting empty.", exc)
            self._records = []
            self._corpus_tokens = []
            self._bm25 = None

    def _save(self) -> None:
        tmp = self.index_file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(
                {"records": self._records, "corpus_tokens": self._corpus_tokens},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        tmp.replace(self.index_file)

    def _rebuild_bm25_object(self) -> None:
        if self._corpus_tokens:
            self._bm25 = BM25Okapi(self._corpus_tokens)
            vocab: set[str] = set()
            for doc_toks in self._corpus_tokens:
                vocab.update(doc_toks)
            self._vocab = vocab
        else:
            self._bm25 = None
            self._vocab = set()

    @property
    def vocabulary(self) -> set[str]:
        with self._lock:
            return set(self._vocab)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def add_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        with self._lock:
            existing_ids = {r["chunk_id"] for r in self._records}
            for c in chunks:
                if c.is_parent or c.chunk_id in existing_ids:
                    continue
                searchable = f"{c.heading} {c.section} {c.chunk_text}".strip()
                toks = tokenize_for_bm25(searchable)
                if not toks:
                    continue
                self._records.append(
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "file_type": c.metadata.get("file_type", ""),
                        "filename": c.source_filename,
                        "page_number": c.page_number,
                    }
                )
                self._corpus_tokens.append(toks)
            self._rebuild_bm25_object()
            self._save()

    def remove_document(self, document_id: str) -> None:
        with self._lock:
            new_records: list[dict[str, Any]] = []
            new_tokens: list[list[str]] = []
            changed = False
            for rec, toks in zip(self._records, self._corpus_tokens):
                if rec["document_id"] == document_id:
                    changed = True
                    continue
                new_records.append(rec)
                new_tokens.append(toks)
            if changed:
                self._records = new_records
                self._corpus_tokens = new_tokens
                self._rebuild_bm25_object()
                self._save()

    def rebuild_from_chunks(self, chunks: list[ChunkRecord]) -> None:
        with self._lock:
            self._records = []
            self._corpus_tokens = []
            for c in chunks:
                if c.is_parent:
                    continue
                searchable = f"{c.heading} {c.section} {c.chunk_text}".strip()
                toks = tokenize_for_bm25(searchable)
                if not toks:
                    continue
                self._records.append(
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "file_type": c.metadata.get("file_type", ""),
                        "filename": c.source_filename,
                        "page_number": c.page_number,
                    }
                )
                self._corpus_tokens.append(toks)
            self._rebuild_bm25_object()
            self._save()

    def search(
        self,
        query: str,
        top_k: int = 20,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if not self._bm25 or not self._records:
                return []
            q_tokens = tokenize_for_bm25(query)
            if not q_tokens:
                return []

            scores = self._bm25.get_scores(q_tokens)
            doc_filter = set(document_ids) if document_ids else None
            type_filter = {t.lower() for t in file_types} if file_types else None

            ranked_indices: list[tuple[int, float]] = []
            for idx, score in enumerate(scores):
                if score <= 0.0:
                    continue
                rec = self._records[idx]
                if doc_filter and rec["document_id"] not in doc_filter:
                    continue
                if type_filter and rec["file_type"].lower() not in type_filter:
                    continue
                ranked_indices.append((idx, float(score)))

            ranked_indices.sort(key=lambda x: x[1], reverse=True)
            results: list[dict[str, Any]] = []
            for idx, score in ranked_indices[:top_k]:
                rec = self._records[idx]
                results.append(
                    {
                        "chunk_id": rec["chunk_id"],
                        "document_id": rec["document_id"],
                        "score": score,
                        "payload": rec,
                    }
                )
            return results

