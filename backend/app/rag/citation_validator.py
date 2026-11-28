"""Verifies generated citations against real retrieved chunks and document metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.database.schemas import CitationReference
from backend.app.database.sqlite_manager import SQLiteManager

CITATION_PATTERN = re.compile(
    r"\[Source:\s*([^,\]]+?)(?:,\s*Page:\s*(\d+))?(?:,\s*Section:\s*([^\]]+))?\]",
    re.IGNORECASE,
)
EVIDENCE_TAG_PATTERN = re.compile(r"\[EVIDENCE\s+(\d+)\]", re.IGNORECASE)


@dataclass
class CitationValidationResult:
    cleaned_answer: str
    citations: list[CitationReference] = field(default_factory=list)
    verified_count: int = 0
    removed_citations: list[str] = field(default_factory=list)


class CitationValidator:
    """Validates inline citations against retrieved chunks and database page metadata."""

    def __init__(self, db: SQLiteManager) -> None:
        self.db = db

    def validate(
        self,
        answer_text: str,
        selected_chunks: list[dict[str, Any]],
    ) -> CitationValidationResult:
        if not selected_chunks:
            # Strip any fabricated [Source: ...] tags if no chunks were provided
            removed = [m.group(0) for m in CITATION_PATTERN.finditer(answer_text)]
            cleaned = CITATION_PATTERN.sub("", answer_text).strip()
            return CitationValidationResult(
                cleaned_answer=cleaned,
                citations=[],
                verified_count=0,
                removed_citations=removed,
            )

        # Lookup authoritative document metadata
        doc_ids = list({c["document_id"] for c in selected_chunks})
        doc_records = {did: self.db.get_document(did) for did in doc_ids}

        by_filename: dict[str, list[dict[str, Any]]] = {}
        for c in selected_chunks:
            by_filename.setdefault(c["filename"].lower(), []).append(c)

        removed: list[str] = []
        used_chunk_ids: set[str] = set()
        used_citations: list[CitationReference] = []

        def _replace_citation(match: re.Match[str]) -> str:
            raw_tag = match.group(0)
            raw_file = (match.group(1) or "").strip()
            raw_page_str = match.group(2)
            raw_page = int(raw_page_str) if raw_page_str and raw_page_str.isdigit() else None

            matched_chunks = by_filename.get(raw_file.lower())
            if matched_chunks is None:
                # Try substring/stem match against retrieved chunks
                for fname_low, clist in by_filename.items():
                    if raw_file.lower() in fname_low or fname_low in raw_file.lower():
                        matched_chunks = clist
                        break

            if not matched_chunks:
                removed.append(raw_tag)
                return ""

            # Pick chunk matching page_number, or validate against document page bounds
            chosen = None
            if raw_page is not None:
                for ch in matched_chunks:
                    p_start = int(ch["page_number"])
                    p_end = int(ch.get("page_end", p_start))
                    if p_start <= raw_page <= p_end:
                        chosen = ch
                        break
                if chosen is None:
                    doc_rec = doc_records.get(matched_chunks[0]["document_id"])
                    if doc_rec and 1 <= raw_page <= max(1, doc_rec.page_count):
                        # Page exists in doc, snap citation to closest retrieved chunk's real page
                        chosen = min(matched_chunks, key=lambda ch: abs(int(ch["page_number"]) - raw_page))
                        removed.append(f"{raw_tag} (adjusted invalid page to retrieved page {chosen['page_number']})")
                    else:
                        removed.append(f"{raw_tag} (invalid page {raw_page})")
                        return ""
            else:
                chosen = matched_chunks[0]

            used_chunk_ids.add(chosen["chunk_id"])
            section = chosen.get("section") or chosen.get("heading") or "General"
            return f"[Source: {chosen['filename']}, Page: {chosen['page_number']}, Section: {section}]"

        cleaned = CITATION_PATTERN.sub(_replace_citation, answer_text)

        # Also resolve any [EVIDENCE k] tags the model emitted into proper verifiable citations
        def _replace_evidence(match: re.Match[str]) -> str:
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(selected_chunks):
                ch = selected_chunks[idx]
                used_chunk_ids.add(ch["chunk_id"])
                section = ch.get("section") or ch.get("heading") or "General"
                return f"[Source: {ch['filename']}, Page: {ch['page_number']}, Section: {section}]"
            removed.append(match.group(0))
            return ""

        cleaned = EVIDENCE_TAG_PATTERN.sub(_replace_evidence, cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

        # Construct verified CitationReference records (referenced chunks first, plus supporting context)
        ordered = [c for c in selected_chunks if c["chunk_id"] in used_chunk_ids]
        if not ordered:
            # Attach retrieved chunks as supporting references if LLM answered without inline tags
            ordered = selected_chunks

        for rank, ch in enumerate(ordered, start=1):
            section = ch.get("section") or ch.get("heading") or "General"
            ref_str = f"[Source: {ch['filename']}, Page: {ch['page_number']}, Section: {section}]"
            used_citations.append(
                CitationReference(
                    citation_id=rank,
                    citation_reference=ref_str,
                    chunk_id=ch["chunk_id"],
                    document_id=ch["document_id"],
                    filename=ch["filename"],
                    page_number=int(ch["page_number"]),
                    section=section,
                    heading=ch.get("heading", ""),
                    excerpt=(ch.get("matched_child_text") or ch["text"])[:450],
                    relevance_rank=rank,
                    rerank_score=ch.get("rerank_score"),
                    verified=True,
                )
            )

        return CitationValidationResult(
            cleaned_answer=cleaned,
            citations=used_citations,
            verified_count=len(used_citations),
            removed_citations=removed,
        )

