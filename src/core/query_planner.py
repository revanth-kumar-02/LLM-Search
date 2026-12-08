"""Deterministic rule-based QueryPlanner for quick and deep search modes."""

import re

from pydantic import BaseModel, Field

from src.core.models import SearchCategory, SearchMode

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_CODE_KEYWORDS = {
    "python",
    "rust",
    "typescript",
    "javascript",
    "golang",
    "fastapi",
    "httpx",
    "asyncio",
    "docker",
    "kubernetes",
    "github",
    "traceback",
    "exception",
    "regex",
    "pytest",
    "sql",
    "api",
    "sdk",
    "pip",
    "npm",
    "stackoverflow",
}

_ACADEMIC_KEYWORDS = {
    "paper",
    "papers",
    "arxiv",
    "doi",
    "journal",
    "empirical",
    "theorem",
    "citation",
    "citations",
    "peer-reviewed",
    "abstract",
    "survey",
    "study",
    "meta-analysis",
}

_NEWS_KEYWORDS = {
    "news",
    "latest",
    "breaking",
    "today",
    "yesterday",
    "announced",
    "release",
    "headlines",
}


class PlannedQuery(BaseModel):
    """Output of deterministic query planning."""

    original_query: str
    normalized_query: str
    detected_category: SearchCategory
    queries: list[str] = Field(min_length=1, max_length=3)


class QueryPlanner:
    """Deterministic, LLM-free query normalizer, intent classifier, and expander."""

    def normalize(self, query: str) -> str:
        """Strip control chars and collapse redundant whitespace."""
        cleaned = _CONTROL_CHARS_RE.sub(" ", query)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        if not cleaned:
            raise ValueError("Query cannot be empty after normalization.")
        return cleaned

    def detect_category(self, normalized_query: str) -> SearchCategory:
        """Classify query intent into a SearchCategory using deterministic keyword rules."""
        tokens = set(re.findall(r"[a-z0-9_+-]+", normalized_query.lower()))

        code_hits = len(tokens & _CODE_KEYWORDS)
        academic_hits = len(tokens & _ACADEMIC_KEYWORDS)
        news_hits = len(tokens & _NEWS_KEYWORDS)

        # Tie-breaking order: academic > code > news > general
        if academic_hits > 0 and academic_hits >= code_hits and academic_hits >= news_hits:
            return SearchCategory.ACADEMIC
        if code_hits > 0 and code_hits >= news_hits:
            return SearchCategory.CODE
        if news_hits > 0:
            return SearchCategory.NEWS
        return SearchCategory.GENERAL

    def plan(
        self,
        query: str,
        mode: SearchMode = SearchMode.QUICK,
        category: SearchCategory = SearchCategory.GENERAL,
        infer_category: bool = True,
    ) -> PlannedQuery:
        """Produce normalized query, resolved category, and 1-3 planned queries."""
        normalized = self.normalize(query)

        resolved_category = category
        if infer_category and category == SearchCategory.GENERAL:
            resolved_category = self.detect_category(normalized)

        if mode == SearchMode.QUICK:
            return PlannedQuery(
                original_query=query,
                normalized_query=normalized,
                detected_category=resolved_category,
                queries=[normalized],
            )

        queries = self._expand_deep(normalized, resolved_category)
        return PlannedQuery(
            original_query=query,
            normalized_query=normalized,
            detected_category=resolved_category,
            queries=queries,
        )

    def _expand_deep(self, normalized: str, category: SearchCategory) -> list[str]:
        """Generate 1-3 focused deterministic variants for Deep mode."""
        variants: list[str] = [normalized]
        words = normalized.split()
        lower = normalized.lower()

        # Avoid expanding complex operator queries or already-long queries.
        if "site:" in lower or '"' in normalized or len(words) > 10:
            return variants

        candidates: list[str] = []
        if category == SearchCategory.CODE:
            if "documentation" not in lower and "docs" not in lower:
                candidates.append(f"{normalized} documentation")
            if "github" not in lower and "example" not in lower:
                candidates.append(f"{normalized} example")
        elif category == SearchCategory.ACADEMIC:
            if "paper" not in lower and "research" not in lower:
                candidates.append(f"{normalized} research paper")
            if "arxiv" not in lower:
                candidates.append(f"{normalized} arxiv")
        elif category == SearchCategory.NEWS:
            if "latest" not in lower and "update" not in lower:
                candidates.append(f"{normalized} latest")
        else:
            if len(words) <= 4 and "overview" not in lower and "guide" not in lower:
                candidates.append(f"{normalized} overview")

        seen = {normalized.lower()}
        for candidate in candidates:
            key = candidate.lower()
            if key not in seen:
                seen.add(key)
                variants.append(candidate)
            if len(variants) >= 3:
                break

        return variants
