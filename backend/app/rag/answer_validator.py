"""Pre-generation evidence sufficiency and post-generation claim verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.app.llm.prompt_templates import INSUFFICIENT_EVIDENCE_RESPONSE
from backend.app.retrieval.query_processor import STOPWORDS

SUMMARY_INTENT_RE = re.compile(
    r"\b(summarize|summary|overview|list\s+all|what\s+is\s+(?:this|the)\s+document|what\s+does\s+.*contain|topics?)\b",
    re.IGNORECASE,
)

NUMBER_PATTERN = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?%?\b|\b\d+(?:[.,]\d+)?%?\b")


@dataclass
class SufficiencyAssessment:
    sufficient: bool
    reason: str | None = None


@dataclass
class AnswerValidationResult:
    faithfulness_score: float
    supported_claims: int
    total_claims: int
    unsupported_claims: list[str] = field(default_factory=list)
    ungrounded_numbers: list[str] = field(default_factory=list)
    insufficient_evidence: bool = False
    hallucination_blocked: bool = False
    warning: str | None = None


def _has_phrase_match(query: str, combined_text: str) -> bool:
    """Check if at least one adjacent pair of meaningful query words co-occurs in order."""
    ordered = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", query)
        if len(t) >= 2 and t.lower() not in STOPWORDS
    ]
    if len(ordered) < 2:
        return True
    for i in range(len(ordered) - 1):
        w1 = re.escape(ordered[i])
        w2 = re.escape(ordered[i + 1])
        pat = rf"\b{w1}(?:\s+(?:of|the|a|an|in|on|for|to|and|or))?\s+{w2}\b"
        if re.search(pat, combined_text):
            return True
    return False


class AnswerValidator:
    """Implements Stage 3 (evidence sufficiency) and Stage 6 (answer claim verification)."""

    def assess_evidence_sufficiency(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        reranker_enabled: bool = True,
    ) -> SufficiencyAssessment:
        if not candidates:
            return SufficiencyAssessment(
                sufficient=False,
                reason="No indexed documents matched the query.",
            )

        q_terms = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", query)
            if len(t) >= 2 and t.lower() not in STOPWORDS
        }
        combined_text = " ".join(
            f"{c.get('heading', '')} {c.get('section', '')} {c.get('text', '')}"
            for c in candidates
        ).lower()

        overlap_count = sum(1 for t in q_terms if t in combined_text)
        overlap_ratio = overlap_count / max(len(q_terms), 1)
        phrase_matched = _has_phrase_match(query, combined_text)
        is_summary = bool(SUMMARY_INTENT_RE.search(query))

        code_tokens = re.findall(r"\b[A-Za-z]{2,}[-_]\d+[A-Za-z0-9_-]*\b", query)
        missing_codes = [c for c in code_tokens if c.lower() not in combined_text]

        top_rerank = max(
            (c["rerank_score"] for c in candidates if c.get("rerank_score") is not None),
            default=None,
        )
        top_dense = max(
            (c["dense_score"] for c in candidates if c.get("dense_score") is not None),
            default=0.0,
        )

        if reranker_enabled and top_rerank is not None:
            if missing_codes and top_rerank < -1.0:
                return SufficiencyAssessment(
                    sufficient=False,
                    reason=f"Referenced identifier(s) {missing_codes} were not found in retrieved evidence.",
                )

            if not is_summary:
                # Strong negative cross-encoder score with weak semantic cosine similarity
                if top_rerank < -5.0 and top_dense < 0.62:
                    return SufficiencyAssessment(
                        sufficient=False,
                        reason=(
                            f"Top reranker score ({top_rerank:.2f}) and semantic similarity ({top_dense:.2f}) "
                            "indicate the indexed documents do not cover this question."
                        ),
                    )
                # Moderate negative cross-encoder score where multi-word query phrase does not co-occur
                # (catches accidental unigram hits like 'shutter speed' + 'low light' for 'speed of light')
                if top_rerank < -1.5 and len(q_terms) >= 2 and not phrase_matched and top_dense < 0.65:
                    return SufficiencyAssessment(
                        sufficient=False,
                        reason=(
                            f"Retrieved passages lack phrase coherence and sufficient relevance "
                            f"(rerank={top_rerank:.2f}, dense={top_dense:.2f})."
                        ),
                    )
                if top_rerank < -6.5 and overlap_ratio < 0.5:
                    return SufficiencyAssessment(
                        sufficient=False,
                        reason=(
                            f"Top reranker score ({top_rerank:.2f}) and term overlap ({overlap_ratio:.0%}) "
                            "indicate the indexed documents do not cover this question."
                        ),
                    )
            else:
                if top_rerank < -10.5 and top_dense < 0.45:
                    return SufficiencyAssessment(
                        sufficient=False,
                        reason="Indexed documents do not contain relevant content for this summary request.",
                    )

        if overlap_ratio == 0.0 and len(q_terms) >= 2 and top_dense < 0.45:
            return SufficiencyAssessment(
                sufficient=False,
                reason="Retrieved passages lack both lexical and semantic support for the question.",
            )

        return SufficiencyAssessment(sufficient=True)

    def validate_answer(
        self,
        query: str,
        answer_text: str,
        selected_chunks: list[dict[str, Any]],
    ) -> AnswerValidationResult:
        if INSUFFICIENT_EVIDENCE_RESPONSE.lower() in answer_text.lower():
            return AnswerValidationResult(
                faithfulness_score=1.0,
                supported_claims=1,
                total_claims=1,
                insufficient_evidence=True,
                hallucination_blocked=False,
            )

        if not selected_chunks:
            return AnswerValidationResult(
                faithfulness_score=0.0,
                supported_claims=0,
                total_claims=1,
                unsupported_claims=["Answer generated without supporting document chunks."],
                hallucination_blocked=True,
                warning="No supporting context chunks available.",
            )

        context_text = " ".join(
            f"{c['filename']} {c.get('section', '')} {c['text']}" for c in selected_chunks
        ).lower()
        # Normalize comma-grouped numbers in context as well for reliable lookup
        context_nums_norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", context_text)
        query_low = query.lower()

        stripped = re.sub(r"\[Source:[^\]]+\]", "", answer_text)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", stripped)
            if len(s.strip()) >= 20 and not s.strip().startswith("#")
        ]
        if not sentences:
            return AnswerValidationResult(
                faithfulness_score=1.0,
                supported_claims=1,
                total_claims=1,
            )

        supported = 0
        unsupported: list[str] = []
        ungrounded_nums: list[str] = []

        for sent in sentences:
            low = sent.lower()
            if any(p in low for p in ("supporting source", "direct answer", "key source")):
                supported += 1
                continue

            sent_no_step = re.sub(r"^\d+[.)]\s*", "", sent)
            nums = NUMBER_PATTERN.findall(sent_no_step)
            bad_nums = []
            for n in nums:
                if len(n) < 2:
                    continue
                n_norm = n.replace(",", "")
                if (
                    n.lower() not in context_text
                    and n_norm not in context_nums_norm
                    and n.lower() not in query_low
                ):
                    bad_nums.append(n)
            if bad_nums:
                ungrounded_nums.extend(bad_nums)

            tokens = [
                t.lower()
                for t in re.findall(r"[A-Za-z0-9]{3,}", sent)
                if t.lower() not in STOPWORDS
            ]
            if not tokens:
                supported += 1
                continue
            hits = sum(1 for t in tokens if t in context_text)
            ratio = hits / len(tokens)
            if ratio >= 0.35 and not bad_nums:
                supported += 1
            else:
                unsupported.append(sent[:180])

        score = round(supported / max(len(sentences), 1), 3)
        hallucination_blocked = bool(
            score < 0.5 or (ungrounded_nums and score < 0.85)
        )
        warning = None
        if unsupported or ungrounded_nums:
            warning = (
                f"Flagged {len(unsupported)} sentence(s) with low evidence overlap"
                + (f" and ungrounded numbers {sorted(set(ungrounded_nums))}" if ungrounded_nums else "")
                + "."
            )

        return AnswerValidationResult(
            faithfulness_score=score,
            supported_claims=supported,
            total_claims=len(sentences),
            unsupported_claims=unsupported[:5],
            ungrounded_numbers=sorted(set(ungrounded_nums))[:10],
            insufficient_evidence=False,
            hallucination_blocked=hallucination_blocked,
            warning=warning,
        )
