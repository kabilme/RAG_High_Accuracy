"""Tokenizer-aware context packing, deduplication, ordering, and conflict detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.app.utils.helpers import estimate_tokens


@dataclass
class ConstructedContext:
    formatted_context: str
    selected_chunks: list[dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    conflict_detected: bool = False
    conflict_notes: list[str] = field(default_factory=list)


class ContextBuilder:
    """Packs reranked evidence chunks into an attribution-preserving LLM prompt context."""

    def build(
        self,
        candidates: list[dict[str, Any]],
        max_chunks: int = 6,
        max_context_tokens: int = 2400,
        token_counter: Callable[[str], int] | None = None,
    ) -> ConstructedContext:
        count_fn = token_counter or estimate_tokens
        if not candidates:
            return ConstructedContext(formatted_context="", selected_chunks=[], total_tokens=0)

        # Deduplicate near-identical passages while preserving multi-source coverage
        selected: list[dict[str, Any]] = []
        seen_signatures: set[str] = set()
        seen_doc_sentences: dict[str, set[str]] = {}
        used_tokens = 0

        # Pass 1: Ensure diversity across top supporting documents first
        seen_docs: set[str] = set()
        prioritized: list[dict[str, Any]] = []
        remainder: list[dict[str, Any]] = []
        for c in candidates:
            if c["document_id"] not in seen_docs:
                seen_docs.add(c["document_id"])
                prioritized.append(c)
            else:
                remainder.append(c)
        ordered_pool = prioritized + remainder

        for cand in ordered_pool:
            if len(selected) >= max_chunks:
                break
            sig = re.sub(r"\s+", " ", cand["text"][:300].lower()).strip()
            if sig in seen_signatures:
                continue

            doc_id = cand["document_id"]
            cand_sents = {
                re.sub(r"\s+", " ", s.lower()).strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", cand["text"])
                if len(s.strip()) >= 25
            }
            prior_sents = seen_doc_sentences.get(doc_id, set())
            if cand_sents and prior_sents:
                overlap = len(cand_sents & prior_sents) / len(cand_sents)
                if overlap >= 0.70:
                    continue

            seen_signatures.add(sig)

            block = self._format_evidence_block(len(selected) + 1, cand)
            btok = count_fn(block)
            if selected and used_tokens + btok > max_context_tokens:
                continue
            selected.append(cand)
            used_tokens += btok
            if cand_sents:
                seen_doc_sentences.setdefault(doc_id, set()).update(cand_sents)

        # Restore logical document & sequence order so procedural steps and tables flow naturally
        selected.sort(key=lambda c: (c["filename"], c["page_number"], c.get("sequence_number", 0)))

        formatted_blocks = [
            self._format_evidence_block(idx + 1, c) for idx, c in enumerate(selected)
        ]
        conflict_detected, conflict_notes = self._detect_source_conflicts(selected)
        full_text = "\n\n".join(formatted_blocks)
        if conflict_detected:
            full_text += (
                "\n\n[SYSTEM NOTE ON SOURCE DISCREPANCIES]: Multiple sources contain differing "
                "numerical figures or claims (" + "; ".join(conflict_notes) + "). "
                "Do NOT silently merge them; cite each source separately and explain the discrepancy."
            )

        return ConstructedContext(
            formatted_context=full_text,
            selected_chunks=selected,
            total_tokens=count_fn(full_text),
            conflict_detected=conflict_detected,
            conflict_notes=conflict_notes,
        )

    @staticmethod
    def _format_evidence_block(index: int, chunk: dict[str, Any]) -> str:
        section_str = chunk.get("section") or chunk.get("heading") or "General"
        return (
            f"[EVIDENCE {index}]\n"
            f"Source: {chunk['filename']} | Page: {chunk['page_number']} | Section: {section_str} | ChunkID: {chunk['chunk_id']}\n"
            f"Content:\n{chunk['text']}"
        )

    @staticmethod
    def _detect_source_conflicts(chunks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        """Flag potential numerical contradictions across distinct source documents."""
        if len({c["document_id"] for c in chunks}) < 2:
            return False, []

        # Compare key-number pairs across different documents (e.g., "14 days" vs "21 days", "$100" vs "$150")
        unit_nums_by_doc: dict[str, set[str]] = {}
        pattern = re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:days?|hours?|months?|years?|%|percent|usd|\$|eur|gb|mb|ms))\b", re.IGNORECASE)
        for c in chunks:
            doc = c["filename"]
            matches = {m.lower().strip() for m in pattern.findall(c["text"])}
            if matches:
                unit_nums_by_doc.setdefault(doc, set()).update(matches)

        if len(unit_nums_by_doc) < 2:
            return False, []

        # Check if same unit appears with different values across documents
        by_unit: dict[str, dict[str, set[str]]] = {}
        for doc, vals in unit_nums_by_doc.items():
            for v in vals:
                parts = re.match(r"([\d.,]+)\s*(.+)", v)
                if parts:
                    num, unit = parts.group(1), parts.group(2).rstrip("s")
                    by_unit.setdefault(unit, {}).setdefault(doc, set()).add(num)

        notes: list[str] = []
        for unit, doc_map in by_unit.items():
            if len(doc_map) >= 2:
                distinct_vals = {tuple(sorted(nums)) for nums in doc_map.values()}
                if len(distinct_vals) >= 2:
                    summary = ", ".join(f"{doc}: {'/'.join(sorted(nums))} {unit}" for doc, nums in doc_map.items())
                    notes.append(summary)
        return bool(notes), notes[:3]

