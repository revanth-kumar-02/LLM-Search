"""Unit tests for URL canonicalization, deduplication, ranking, and pagination."""

from datetime import UTC, datetime

from src.core.deduplicator import canonicalize_url, deduplicate_results
from src.core.models import ProviderResult
from src.core.ranker import AggregationRanker, paginate_results


def test_url_canonicalization_and_tracking_removal() -> None:
    """Canonicalization normalizes scheme/host/ports/slashes/fragments and strips trackers."""
    url1 = "HTTP://Example.COM:80/docs/page/?utm_source=x&id=42&utm_medium=y#section"
    url2 = "https://example.com:443/docs/page?id=42&fbclid=abc"

    c1 = canonicalize_url(url1)
    c2 = canonicalize_url(url2)

    assert c1 == "https://example.com/docs/page?id=42"
    assert c1 == c2
    # Resource-identifying query params must remain intact.
    assert "id=42" in c1


def test_duplicate_merging_preserves_attribution_and_richest_metadata() -> None:
    """Duplicates across providers merge contributing_providers, snippets, and ranks."""
    batch1 = [
        ProviderResult(
            title="HTTPX Docs",
            url="http://www.python-httpx.org/async/?utm_source=ddg",
            snippet="Short snippet",
            source_provider="searxng",
            raw_score=1.2,
        )
    ]
    batch2 = [
        ProviderResult(
            title="HTTPX Docs",
            url="https://www.python-httpx.org/async#quickstart",
            snippet="Much longer and more informative async client snippet.",
            published_at=datetime(2026, 5, 1, tzinfo=UTC),
            source_provider="github",
            metadata={"stars": 14000},
        )
    ]

    deduped = deduplicate_results([batch1, batch2])
    assert len(deduped) == 1
    item = deduped[0]
    assert item.canonical_url == "https://www.python-httpx.org/async"
    assert item.url == "https://www.python-httpx.org/async#quickstart"
    assert item.source_provider == "searxng"
    assert item.contributing_providers == ["searxng", "github"]
    assert item.snippet == "Much longer and more informative async client snippet."
    assert item.metadata["stars"] == 14000


def test_deterministic_ranking_and_post_ranking_pagination() -> None:
    """Ranking is deterministic, consensus-aware, and paginated after global sort."""
    b_a = [
        ProviderResult(
            title="Alpha Guide",
            url="https://b.example.com/alpha",
            snippet="python asyncio guide",
            source_provider="p1",
        ),
        ProviderResult(
            title="Zeta Guide",
            url="https://a.example.com/zeta",
            snippet="python asyncio guide",
            source_provider="p1",
        ),
    ]
    b_b = [
        ProviderResult(
            title="Consensus Doc",
            url="https://c.example.com/consensus",
            snippet="python asyncio",
            source_provider="p2",
        ),
    ]
    b_c = [
        ProviderResult(
            title="Consensus Doc",
            url="https://c.example.com/consensus?utm_source=p1",
            snippet="python asyncio",
            source_provider="p1",
        ),
    ]

    deduped = deduplicate_results([b_a, b_b, b_c])
    ranker = AggregationRanker()
    now = datetime(2026, 12, 8, tzinfo=UTC)

    ranked1 = ranker.score_and_rank("python asyncio", deduped, now=now)
    ranked2 = ranker.score_and_rank("python asyncio", list(reversed(deduped)), now=now)

    # Order must be identical regardless of input order.
    assert [r.canonical_url for r in ranked1] == [r.canonical_url for r in ranked2]
    # Multi-provider consensus item must rank first.
    assert ranked1[0].canonical_url == "https://c.example.com/consensus"

    # Pagination after ranking slices cleanly.
    page1 = paginate_results(ranked1, page=1, page_size=2)
    page2 = paginate_results(ranked1, page=2, page_size=2)
    assert len(page1) == 2
    assert len(page2) == 1
    assert page1[0].canonical_url == ranked1[0].canonical_url
    assert page2[0].canonical_url == ranked1[2].canonical_url
