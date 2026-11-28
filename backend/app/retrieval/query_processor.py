"""Query analysis, normalization, follow-up resolution, subquestion splitting, and expansion."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "its", "may", "me",
    "my", "of", "on", "or", "our", "should", "show", "tell", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "us", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your", "please", "explain",
}

COMMON_ACRONYMS = {
    "rag": "Retrieval-Augmented Generation",
    "llm": "Large Language Model",
    "gpu": "Graphics Processing Unit",
    "cpu": "Central Processing Unit",
    "vram": "Video RAM",
    "ocr": "Optical Character Recognition",
    "sla": "Service Level Agreement",
    "kpi": "Key Performance Indicator",
    "api": "Application Programming Interface",
    "roi": "Return on Investment",
    "gdpr": "General Data Protection Regulation",
    "nda": "Non-Disclosure Agreement",
}

PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|former|latter|same|above)\b",
    re.IGNORECASE,
)


@dataclass
class ProcessedQuery:
    original_query: str
    normalized_query: str
    resolved_query: str
    keywords: list[str] = field(default_factory=list)
    exact_tokens: list[str] = field(default_factory=list)
    subquestions: list[str] = field(default_factory=list)
    expanded_queries: list[str] = field(default_factory=list)


class QueryProcessor:
    """Analyzes user questions prior to hybrid dense + BM25 retrieval."""

    def __init__(self, known_vocabulary: set[str] | None = None) -> None:
        self.known_vocabulary: set[str] = known_vocabulary or set()

    def update_vocabulary(self, tokens: set[str]) -> None:
        self.known_vocabulary = tokens

    def process(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> ProcessedQuery:
        cleaned = re.sub(r"\s+", " ", query).strip()
        resolved = self._resolve_followup(cleaned, conversation_history or [])
        exact_tokens = self._extract_exact_tokens(resolved)
        corrected = self._safe_spelling_correction(resolved, exact_tokens)
        keywords = self._extract_keywords(corrected, exact_tokens)
        subquestions = self._split_subquestions(corrected)
        expanded = self._build_expanded_queries(corrected, keywords, subquestions)

        return ProcessedQuery(
            original_query=query,
            normalized_query=cleaned,
            resolved_query=corrected,
            keywords=keywords,
            exact_tokens=exact_tokens,
            subquestions=subquestions,
            expanded_queries=expanded,
        )

    def _resolve_followup(self, query: str, history: list[dict[str, str]]) -> str:
        """Resolve pronouns/ellipsis using the latest user/assistant turns safely."""
        if not history:
            return query
        needs_context = bool(PRONOUN_PATTERN.search(query)) or len(query.split()) <= 5
        if not needs_context:
            return query

        recent_context_terms: list[str] = []
        for turn in reversed(history[-4:]):
            if turn.get("role") == "user":
                content = turn.get("content", "").strip()
                if content and content.lower() != query.lower():
                    # Carry forward salient topic nouns/entities from previous user question
                    recent_context_terms.append(content)
                    break
        if not recent_context_terms:
            return query
        return f"{query} (context: {recent_context_terms[0]})"

    @staticmethod
    def _extract_exact_tokens(text: str) -> list[str]:
        """Extract numbers, dates, product codes, identifiers, and uppercase acronyms."""
        patterns = [
            r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",      # ISO dates
            r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",    # Numeric dates
            r"\b[A-Z]{2,}(?:[-_][A-Z0-9]+)+\b",      # Codes like SEC-282000, ISO-9001
            r"\b[A-Za-z]+[-_]\d+[A-Za-z0-9_-]*\b",   # Alphanumeric IDs
            r"\b\d+(?:\.\d+)?%?\b",                  # Numbers and percentages
            r"\b[A-Z]{2,8}\b",                       # Acronyms
        ]
        found: list[str] = []
        seen: set[str] = set()
        for pat in patterns:
            for m in re.findall(pat, text):
                if m not in seen:
                    seen.add(m)
                    found.append(m)
        return found

    def _safe_spelling_correction(self, text: str, exact_tokens: list[str]) -> str:
        """Correct minor typos against indexed vocabulary without touching exact codes/numbers."""
        if not self.known_vocabulary or len(self.known_vocabulary) < 20:
            return text
        protected = set(exact_tokens)
        words = text.split()
        out: list[str] = []
        for w in words:
            stripped = re.sub(r"[^\w\-]", "", w)
            if (
                not stripped
                or stripped in protected
                or any(ch.isdigit() for ch in stripped)
                or stripped.isupper()
                or len(stripped) < 5
                or stripped.lower() in STOPWORDS
                or stripped.lower() in self.known_vocabulary
            ):
                out.append(w)
                continue
            matches = difflib.get_close_matches(stripped.lower(), self.known_vocabulary, n=1, cutoff=0.86)
            if matches:
                out.append(w.replace(stripped, matches[0]))
            else:
                out.append(w)
        return " ".join(out)

    @staticmethod
    def _extract_keywords(text: str, exact_tokens: list[str]) -> list[str]:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", text)
        keywords: list[str] = list(exact_tokens)
        seen = {k.lower() for k in keywords}
        for tok in tokens:
            low = tok.lower()
            if low in STOPWORDS or len(low) < 2:
                continue
            if low not in seen:
                seen.add(low)
                keywords.append(tok)
        return keywords

    @staticmethod
    def _split_subquestions(text: str) -> list[str]:
        """Split compound questions containing multiple independent subquestions."""
        # Strip "(context: ...)" suffix before splitting
        base = re.split(r"\s*\(context:", text, maxsplit=1)[0].strip()
        parts = [p.strip() for p in re.split(r"\?\s+|;\s+", base) if p.strip()]
        if len(parts) > 1:
            return [p if p.endswith("?") else f"{p}?" for p in parts[:4]]

        # Split on ", and what/how/when/where/who/why/which"
        conj_parts = re.split(
            r",?\s+\band\s+(?=(?:what|how|when|where|who|why|which|compare|list|explain)\b)",
            base,
            flags=re.IGNORECASE,
        )
        if len(conj_parts) > 1:
            return [p.strip() for p in conj_parts[:4] if p.strip()]
        return [text]

    @staticmethod
    def _build_expanded_queries(
        resolved_query: str,
        keywords: list[str],
        subquestions: list[str],
    ) -> list[str]:
        queries: list[str] = [resolved_query]
        seen = {resolved_query.lower()}

        # Expand recognized acronyms while preserving original terms
        acr_expansions: list[str] = []
        for kw in keywords:
            exp = COMMON_ACRONYMS.get(kw.lower())
            if exp and exp.lower() not in resolved_query.lower():
                acr_expansions.append(exp)
        if acr_expansions:
            exp_q = f"{resolved_query} {' '.join(acr_expansions[:2])}"
            if exp_q.lower() not in seen:
                seen.add(exp_q.lower())
                queries.append(exp_q)

        for sq in subquestions:
            if sq.lower() not in seen:
                seen.add(sq.lower())
                queries.append(sq)

        if keywords:
            kw_query = " ".join(keywords[:12])
            if kw_query.lower() not in seen and len(keywords) >= 2:
                queries.append(kw_query)

        return queries[:5]

