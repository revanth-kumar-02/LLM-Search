"""Deterministic aggregation-level ranking and post-ranking pagination."""

import re
from datetime import UTC, datetime

from src.core.models import AggregatedResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _recency_bonus(published_at: datetime | None, now: datetime) -> float:
    if published_at is None:
        return 0.0
    dt = published_at if published_at.tzinfo else published_at.replace(tzinfo=UTC)
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    # Bounded 0.0 - 0.10 decay over ~1 year.
    return round(0.10 / (1.0 + (age_days / 30.0)), 4)


class AggregationRanker:
    """Deterministic multi-signal ranker using RRF, consensus, text overlap, and recency."""

    def __init__(self, rrf_k: float = 60.0) -> None:
        self.rrf_k = rrf_k

    def score_and_rank(
        self,
        query: str,
        results: list[AggregatedResult],
        now: datetime | None = None,
    ) -> list[AggregatedResult]:
        """Score aggregated results deterministically and sort with stable tie-breaking."""
        if not results:
            return []

        ref_now = now or datetime.now(tz=UTC)
        q_tokens = _tokenize(query)

        scored: list[AggregatedResult] = []
        for item in results:
            # 1. Reciprocal Rank Fusion across contributing providers (prevents volume bias).
            rrf_score = sum(
                1.0 / (self.rrf_k + rank) for rank in item.provider_ranks.values()
            )
            # Scale RRF into a readable [0, ~1] range.
            rrf_scaled = rrf_score * self.rrf_k

            # 2. Multi-provider consensus bonus.
            consensus_bonus = 0.25 * max(0, len(item.contributing_providers) - 1)

            # 3. Query-term overlap in title and snippet.
            if q_tokens:
                title_tokens = _tokenize(item.title)
                snippet_tokens = _tokenize(item.snippet)
                title_overlap = len(q_tokens & title_tokens) / len(q_tokens)
                snippet_overlap = len(q_tokens & snippet_tokens) / len(q_tokens)
            else:
                title_overlap = 0.0
                snippet_overlap = 0.0

            # 4. Bounded recency signal.
            recency = _recency_bonus(item.published_at, ref_now)

            total_score = round(
                rrf_scaled
                + consensus_bonus
                + (0.50 * title_overlap)
                + (0.25 * snippet_overlap)
                + recency,
                6,
            )
            item.relevance_score = total_score
            scored.append(item)

        # Deterministic sort: highest score first, canonical_url ascending on ties.
        scored.sort(key=lambda r: (-r.relevance_score, r.canonical_url))
        return scored


def paginate_results(
    results: list[AggregatedResult],
    page: int,
    page_size: int,
) -> list[AggregatedResult]:
    """Slice globally ranked, deduplicated results by 1-based page and page_size."""
    start = (page - 1) * page_size
    end = start + page_size
    return results[start:end]
