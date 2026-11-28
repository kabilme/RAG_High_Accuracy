"""Structure-aware hierarchical chunking with parent-child retrieval pairs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.database.schemas import ChunkRecord
from backend.app.ingestion import ExtractedBlock, ExtractedDocument
from backend.app.utils.helpers import estimate_tokens, new_id


@dataclass
class _AtomicUnit:
    text: str
    page_number: int
    heading: str
    section: str
    block_type: str
    is_atomic: bool  # Tables, definitions, numbered sequences kept intact when <= max_tokens


class StructureAwareChunker:
    """Splits extracted documents along headings, tables, lists, paragraphs, and sentences.

    Produces parent chunks (rich section context) and child chunks (precise embedding units).
    """

    def __init__(
        self,
        parent_chunk_tokens: int = 512,
        parent_overlap_tokens: int = 80,
        child_chunk_tokens: int = 180,
        child_overlap_tokens: int = 35,
        min_chunk_tokens: int = 40,
        max_chunk_tokens: int = 800,
    ) -> None:
        self.parent_chunk_tokens = parent_chunk_tokens
        self.parent_overlap_tokens = parent_overlap_tokens
        self.child_chunk_tokens = child_chunk_tokens
        self.child_overlap_tokens = child_overlap_tokens
        self.min_chunk_tokens = min_chunk_tokens
        self.max_chunk_tokens = max_chunk_tokens

    def chunk_document(
        self,
        doc: ExtractedDocument,
        document_id: str,
        file_hash: str,
        embedding_model: str,
    ) -> list[ChunkRecord]:
        """Generate parent and child ChunkRecords preserving source fidelity and metadata."""
        units = self._extract_semantic_units(doc.blocks)
        parents = self._build_parent_chunks(units, doc, document_id, file_hash, embedding_model)
        children = self._build_child_chunks(parents, doc, document_id, file_hash, embedding_model)
        return [*parents, *children]

    def _extract_semantic_units(self, blocks: list[ExtractedBlock]) -> list[_AtomicUnit]:
        units: list[_AtomicUnit] = []
        for blk in blocks:
            if blk.block_type == "table":
                units.append(
                    _AtomicUnit(
                        text=blk.text,
                        page_number=blk.page_number,
                        heading=blk.heading,
                        section=blk.section,
                        block_type="table",
                        is_atomic=True,
                    )
                )
                continue

            # Split block into paragraphs while grouping numbered steps & Q&A pairs
            raw_paras = [p.strip() for p in re.split(r"\n{2,}", blk.text) if p.strip()]
            i = 0
            while i < len(raw_paras):
                para = raw_paras[i]
                # Keep short heading attached to its following paragraph
                if re.match(r"^#{1,6}\s+", para) and i + 1 < len(raw_paras):
                    merged = f"{para}\n\n{raw_paras[i + 1]}"
                    i += 2
                    units.append(
                        _AtomicUnit(
                            text=merged,
                            page_number=blk.page_number,
                            heading=blk.heading or para.lstrip("# ").strip(),
                            section=blk.section,
                            block_type="paragraph",
                            is_atomic=False,
                        )
                    )
                    continue

                # Keep Question + Answer pairs together
                if (
                    re.match(r"^(?:Q[:.\s]|Question[:.\s]|.+\?$)", para, re.IGNORECASE)
                    and i + 1 < len(raw_paras)
                    and estimate_tokens(para) + estimate_tokens(raw_paras[i + 1]) <= self.max_chunk_tokens
                ):
                    merged = f"{para}\n\n{raw_paras[i + 1]}"
                    i += 2
                    units.append(
                        _AtomicUnit(
                            text=merged,
                            page_number=blk.page_number,
                            heading=blk.heading,
                            section=blk.section,
                            block_type="qa",
                            is_atomic=True,
                        )
                    )
                    continue

                # Keep Markdown tables embedded inside paragraphs atomic
                if "|" in para and "\n| ---" in para:
                    units.append(
                        _AtomicUnit(
                            text=para,
                            page_number=blk.page_number,
                            heading=blk.heading,
                            section=blk.section,
                            block_type="table",
                            is_atomic=True,
                        )
                    )
                    i += 1
                    continue

                # Keep numbered procedural lists or definition groups atomic when within max limit
                is_numbered = bool(re.match(r"^(?:1[.)]|Step\s+1\b)", para, re.IGNORECASE))
                is_definition = bool(re.match(r"^[A-Z][^:\n]{1,60}:\s+\S+", para))
                units.append(
                    _AtomicUnit(
                        text=para,
                        page_number=blk.page_number,
                        heading=blk.heading,
                        section=blk.section,
                        block_type="list" if is_numbered else ("definition" if is_definition else blk.block_type),
                        is_atomic=is_numbered or is_definition,
                    )
                )
                i += 1
        return units

    def _build_parent_chunks(
        self,
        units: list[_AtomicUnit],
        doc: ExtractedDocument,
        document_id: str,
        file_hash: str,
        embedding_model: str,
    ) -> list[ChunkRecord]:
        parents: list[ChunkRecord] = []
        buf: list[_AtomicUnit] = []
        buf_tokens = 0
        seq = 0

        def flush_buffer() -> None:
            nonlocal seq, buf, buf_tokens
            if not buf:
                return
            combined = "\n\n".join(u.text for u in buf).strip()
            tok = estimate_tokens(combined)
            # Merge tiny trailing parent into previous parent ONLY if same section & page
            if (
                tok < self.min_chunk_tokens
                and parents
                and parents[-1].section == buf[0].section
                and parents[-1].page_number == buf[0].page_number
                and parents[-1].token_count + tok <= self.max_chunk_tokens
            ):
                parents[-1].chunk_text = f"{parents[-1].chunk_text}\n\n{combined}"
                parents[-1].token_count = estimate_tokens(parents[-1].chunk_text)
                parents[-1].page_end = max(parents[-1].page_end, max(u.page_number for u in buf))
                buf = []
                buf_tokens = 0
                return

            parents.append(
                ChunkRecord(
                    chunk_id=new_id("pchk"),
                    document_id=document_id,
                    chunk_text=combined,
                    heading=buf[0].heading,
                    section=buf[0].section,
                    page_number=min(u.page_number for u in buf),
                    page_end=max(u.page_number for u in buf),
                    sequence_number=seq,
                    parent_chunk_id=None,
                    is_parent=True,
                    embedding_model=embedding_model,
                    source_filename=doc.filename,
                    file_hash=file_hash,
                    token_count=tok,
                    metadata={"file_type": doc.file_type},
                )
            )
            seq += 1

            # Retain controlled tail overlap across non-table units in the same section
            if self.parent_overlap_tokens > 0 and buf and not buf[-1].is_atomic:
                tail_units: list[_AtomicUnit] = []
                tail_tok = 0
                for u in reversed(buf):
                    ut = estimate_tokens(u.text)
                    if tail_tok + ut <= self.parent_overlap_tokens:
                        tail_units.insert(0, u)
                        tail_tok += ut
                    else:
                        break
                buf = tail_units
                buf_tokens = tail_tok
            else:
                buf = []
                buf_tokens = 0

        for unit in units:
            utok = estimate_tokens(unit.text)
            # If single unit exceeds max_chunk_tokens, split by table rows or sentences
            if utok > self.max_chunk_tokens:
                flush_buffer()
                sub_texts = self._split_oversized_unit(unit)
                for st in sub_texts:
                    parents.append(
                        ChunkRecord(
                            chunk_id=new_id("pchk"),
                            document_id=document_id,
                            chunk_text=st,
                            heading=unit.heading,
                            section=unit.section,
                            page_number=unit.page_number,
                            page_end=unit.page_number,
                            sequence_number=seq,
                            parent_chunk_id=None,
                            is_parent=True,
                            embedding_model=embedding_model,
                            source_filename=doc.filename,
                            file_hash=file_hash,
                            token_count=estimate_tokens(st),
                            metadata={"file_type": doc.file_type, "block_type": unit.block_type},
                        )
                    )
                    seq += 1
                buf = []
                buf_tokens = 0
                continue

            # Start a fresh parent chunk when section or heading changes
            if buf and (
                (unit.section and buf[0].section and unit.section != buf[0].section)
                or (unit.heading and buf[-1].heading and unit.heading != buf[-1].heading)
            ):
                flush_buffer()
                buf = []
                buf_tokens = 0

            if buf and buf_tokens + utok > self.parent_chunk_tokens:
                flush_buffer()
                # If section changed in overlap cleanup, discard
                if buf and unit.section != buf[0].section:
                    buf = []
                    buf_tokens = 0

            buf.append(unit)
            buf_tokens += utok

        flush_buffer()
        return parents

    def _build_child_chunks(
        self,
        parents: list[ChunkRecord],
        doc: ExtractedDocument,
        document_id: str,
        file_hash: str,
        embedding_model: str,
    ) -> list[ChunkRecord]:
        children: list[ChunkRecord] = []
        seq = 0

        for parent in parents:
            if parent.token_count <= self.child_chunk_tokens + 40:
                children.append(
                    ChunkRecord(
                        chunk_id=new_id("chk"),
                        document_id=document_id,
                        chunk_text=parent.chunk_text,
                        heading=parent.heading,
                        section=parent.section,
                        page_number=parent.page_number,
                        page_end=parent.page_end,
                        sequence_number=seq,
                        parent_chunk_id=parent.chunk_id,
                        is_parent=False,
                        embedding_model=embedding_model,
                        source_filename=doc.filename,
                        file_hash=file_hash,
                        token_count=parent.token_count,
                        metadata={"file_type": doc.file_type},
                    )
                )
                seq += 1
                continue

            # Split parent along sentence / line boundaries into overlapping child chunks
            sub_chunks = self._split_text_by_sentences(
                parent.chunk_text,
                max_tokens=self.child_chunk_tokens,
                overlap_tokens=self.child_overlap_tokens,
            )
            for st in sub_chunks:
                children.append(
                    ChunkRecord(
                        chunk_id=new_id("chk"),
                        document_id=document_id,
                        chunk_text=st,
                        heading=parent.heading,
                        section=parent.section,
                        page_number=parent.page_number,
                        page_end=parent.page_end,
                        sequence_number=seq,
                        parent_chunk_id=parent.chunk_id,
                        is_parent=False,
                        embedding_model=embedding_model,
                        source_filename=doc.filename,
                        file_hash=file_hash,
                        token_count=estimate_tokens(st),
                        metadata={"file_type": doc.file_type},
                    )
                )
                seq += 1
        return children

    def _split_oversized_unit(self, unit: _AtomicUnit) -> list[str]:
        if unit.block_type == "table":
            lines = unit.text.splitlines()
            if len(lines) >= 3 and lines[1].startswith("| ---"):
                header = "\n".join(lines[:2])
                rows = lines[2:]
                chunks: list[str] = []
                cur: list[str] = []
                cur_tok = estimate_tokens(header)
                for r in rows:
                    rt = estimate_tokens(r)
                    if cur and cur_tok + rt > self.parent_chunk_tokens:
                        chunks.append(header + "\n" + "\n".join(cur))
                        cur = [r]
                        cur_tok = estimate_tokens(header) + rt
                    else:
                        cur.append(r)
                        cur_tok += rt
                if cur:
                    chunks.append(header + "\n" + "\n".join(cur))
                return chunks or [unit.text]

        return self._split_text_by_sentences(
            unit.text,
            max_tokens=self.parent_chunk_tokens,
            overlap_tokens=self.parent_overlap_tokens,
        )

    @staticmethod
    def _split_text_by_sentences(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
        # Split by sentence endings or newlines while keeping non-empty parts
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if not sentences:
            return [text]

        chunks: list[str] = []
        cur: list[str] = []
        cur_tok = 0

        for sent in sentences:
            st = estimate_tokens(sent)
            if st > max_tokens:
                # Hard word-level split only as a last resort for huge unbroken strings
                if cur:
                    chunks.append(" ".join(cur))
                    cur = []
                    cur_tok = 0
                words = sent.split()
                step = max(20, int(max_tokens * 0.7))
                ov = max(5, int(overlap_tokens * 0.7))
                idx = 0
                while idx < len(words):
                    chunks.append(" ".join(words[idx : idx + step]))
                    idx += max(1, step - ov)
                continue

            if cur and cur_tok + st > max_tokens:
                chunks.append(" ".join(cur))
                # Overlap tail sentences
                ov_buf: list[str] = []
                ov_tok = 0
                for prev in reversed(cur):
                    pt = estimate_tokens(prev)
                    if ov_tok + pt <= overlap_tokens:
                        ov_buf.insert(0, prev)
                        ov_tok += pt
                    else:
                        break
                cur = ov_buf
                cur_tok = ov_tok

            cur.append(sent)
            cur_tok += st

        if cur:
            chunks.append(" ".join(cur))
        return chunks

