"""General text, tokenization estimation, and formatting helpers."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    """Generate a compact collision-resistant identifier."""
    uid = uuid.uuid4().hex
    return f"{prefix}_{uid}" if prefix else uid


def estimate_tokens(text: str) -> int:
    """Fast conservative token count estimator when model tokenizer is unavailable.

    Uses ~3.6 chars/token + word adjustment so context packing stays safely within limits.
    """
    if not text:
        return 0
    words = len(text.split())
    char_est = len(text) / 3.6
    return max(1, int(max(words * 1.3, char_est)))


def redact_sensitive_paths(text: str) -> str:
    """Redact local filesystem drive paths from user-facing error details."""
    text = re.sub(r"[A-Za-z]:\\[^\s\"']+", "<local-path>", text)
    text = re.sub(r"/(?:home|Users|root|var|tmp|opt)/[^\s\"']+", "<local-path>", text)
    return text


_SOURCE_TAG_RE = re.compile(r"\[Source:[^\]]+\]", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:\d+[\.\)]\s*|[-*•]\s*)")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:(?<!\b\d)(?<!\b\d\d)(?<!\bNo)(?<!\bArt)(?<!\bSec)(?<!\bCl)(?<!\bs)\.[ \t]*(?:\[Source:[^\]]+\])?|[!?][ \t]*(?:\[Source:[^\]]+\])?)[ \t]+(?=(?!\[Source:)[A-Z0-9\"'(\[])"
)


def _norm_dedup_text(text: str, strip_sources: bool = True, strip_bullet: bool = False) -> str:
    cleaned = _SOURCE_TAG_RE.sub("", text) if strip_sources else text
    if strip_bullet:
        cleaned = _BULLET_PREFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return re.sub(r"[.!?]+$", "", cleaned).strip()


def _is_structured_row_or_fence(block: str) -> bool:
    stripped = block.lstrip()
    if stripped.startswith("```"):
        return True
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return bool(lines) and all(ln.startswith("|") for ln in lines)


def has_repetition_loop(text: str) -> bool:
    """Detect repetitive multi-word blocks, paragraphs, or sentences mid-stream."""
    s = text.rstrip()
    if len(s) < 130:
        return False

    # 1. Exact consecutive block repeat of any period >= 65 chars (B + B at tail)
    anchor_len = 65
    tail = s[-anchor_len:]
    if not _is_structured_row_or_fence(tail):
        tail_core = _SOURCE_TAG_RE.sub("", tail)
        if len(re.findall(r"[A-Za-z0-9]+", tail_core)) >= 8:
            search_end = len(s) - anchor_len
            while search_end >= anchor_len:
                pos = s.rfind(tail, 0, search_end)
                if pos == -1:
                    break
                period = (len(s) - anchor_len) - pos
                if period >= anchor_len and len(s) >= 2 * period:
                    if s[-period:] == s[-2 * period : -period]:
                        return True
                search_end = pos + anchor_len - 1

    # 2. Long verbatim repeat (>= 110 chars, >= 14 words) anywhere in the stream
    long_win = 110
    if len(s) >= long_win * 2:
        long_tail = s[-long_win:]
        if not _is_structured_row_or_fence(long_tail):
            if len(re.findall(r"[A-Za-z0-9]+", _SOURCE_TAG_RE.sub("", long_tail))) >= 14:
                if s.rfind(long_tail, 0, len(s) - 10) != -1:
                    return True

    # 2. Repeated completed paragraphs (>= 80 chars) or 3+ identical sentences (>= 50 chars)
    paras = [p for p in re.split(r"\n{2,}", s) if p.strip()]
    seen_paras: set[str] = set()
    for para in paras[:-1] if not s.endswith("\n\n") else paras:
        if _is_structured_row_or_fence(para):
            continue
        norm_p = _norm_dedup_text(para)
        if len(norm_p) >= 80 and len(norm_p.split()) >= 10:
            if norm_p in seen_paras:
                return True
            seen_paras.add(norm_p)

    sent_counts: dict[str, int] = {}
    for para in paras:
        if _is_structured_row_or_fence(para):
            continue
        for line in para.splitlines():
            for sent in _SENTENCE_SPLIT_RE.split(line.strip()):
                norm_s = _norm_dedup_text(sent, strip_sources=True, strip_bullet=True)
                if len(norm_s) >= 50 and len(norm_s.split()) >= 8:
                    sent_counts[norm_s] = sent_counts.get(norm_s, 0) + 1
                    if sent_counts[norm_s] >= 3:
                        return True
    return False


def deduplicate_repetitions(text: str) -> str:
    """Remove repeated paragraphs, duplicated sentences, and truncated loop tails cleanly."""
    if not text or not text.strip():
        return text

    raw_paras = re.split(r"\n{2,}", text.strip())
    kept_paras: list[str] = []
    seen_paras: set[str] = set()
    seen_sentences: set[str] = set()
    prev_norm_para = ""
    prev_norm_sent = ""

    for raw_para in raw_paras:
        para = raw_para.strip()
        if not para:
            continue
        norm_p = _norm_dedup_text(para)

        if _is_structured_row_or_fence(para):
            if norm_p != prev_norm_para:
                kept_paras.append(para)
                prev_norm_para = norm_p
            continue

        if len(norm_p) >= 18 and norm_p == prev_norm_para:
            continue
        if len(norm_p) >= 40 and len(norm_p.split()) >= 6 and norm_p in seen_paras:
            continue

        # Deduplicate repeated sentences line-by-line so Markdown lists/headings preserve line breaks
        kept_lines: list[str] = []
        for line in para.splitlines():
            line_stripped = line.strip()
            if not line_stripped:
                continue
            sentences = _SENTENCE_SPLIT_RE.split(line_stripped)
            kept_sents: list[str] = []
            for sent in sentences:
                s_clean = sent.strip()
                if not s_clean:
                    continue
                norm_s = _norm_dedup_text(s_clean, strip_sources=True, strip_bullet=True)
                if len(norm_s) >= 20 and norm_s == prev_norm_sent:
                    continue
                if len(norm_s) >= 40 and len(norm_s.split()) >= 6 and norm_s in seen_sentences:
                    continue
                kept_sents.append(s_clean)
                if norm_s:
                    seen_sentences.add(norm_s)
                    prev_norm_sent = norm_s
            if kept_sents:
                kept_lines.append(" ".join(kept_sents))

        if not kept_lines:
            continue

        rebuilt_para = "\n".join(kept_lines)
        rebuilt_norm = _norm_dedup_text(rebuilt_para)
        if len(rebuilt_norm) >= 40 and len(rebuilt_norm.split()) >= 6 and rebuilt_norm in seen_paras:
            continue

        kept_paras.append(rebuilt_para)
        seen_paras.add(rebuilt_norm)
        seen_paras.add(norm_p)
        prev_norm_para = rebuilt_norm

    if not kept_paras:
        return text.strip()

    # Trim an incomplete trailing fragment when it starts repeating an earlier sentence/paragraph
    last_para = kept_paras[-1].rstrip()
    if last_para and last_para[-1] not in ".!?]\"'`:" and not _is_structured_row_or_fence(last_para):
        norm_tail = _norm_dedup_text(last_para, strip_sources=False, strip_bullet=True)
        earlier_pool = seen_sentences | seen_paras
        if len(norm_tail) >= 12 and any(
            prior.startswith(norm_tail) and len(prior) > len(norm_tail)
            for prior in earlier_pool
        ):
            kept_paras.pop()
        else:
            # Also check incomplete final sentence after the last completed sentence inside last_para
            parts = _SENTENCE_SPLIT_RE.split(last_para)
            if len(parts) >= 2:
                trailing = parts[-1].strip()
                norm_trailing = _norm_dedup_text(trailing, strip_sources=False, strip_bullet=True)
                if (
                    trailing
                    and trailing[-1] not in ".!?]\"'`:"
                    and len(norm_trailing) >= 12
                    and any(
                        prior.startswith(norm_trailing) and len(prior) > len(norm_trailing)
                        for prior in earlier_pool
                    )
                ):
                    kept_paras[-1] = " ".join(p.strip() for p in parts[:-1] if p.strip())

    # Drop a trailing introductory stub ("Article 342 states:") left dangling after duplicates were stripped
    while len(kept_paras) >= 2 and kept_paras[-1].rstrip().endswith(":"):
        stub_norm = _norm_dedup_text(kept_paras[-1])
        if len(stub_norm) <= 120:
            kept_paras.pop()
        else:
            break

    return "\n\n".join(p for p in kept_paras if p).strip()

