"""Mocked unit tests for SearXNG and Wikipedia provider adapters."""

import httpx
import pytest
import respx
from src.core.models import NetworkErrorKind, SearchCategory
from src.monitoring.health import ProviderHealthRegistry
from src.providers.searxng import SearXNGProvider
from src.providers.wikipedia import WikipediaProvider


@pytest.mark.asyncio
async def test_searxng_valid_and_empty_responses() -> None:
    """SearXNG normalizes valid JSON results and handles empty result lists."""
    registry = ProviderHealthRegistry()
    with respx.mock:
        route = respx.get("http://searxng:8080/search").mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Python HTTPX",
                            "url": "https://www.python-httpx.org/",
                            "content": "Async HTTP client",
                            "publishedDate": "2026-01-10T12:00:00Z",
                            "engine": "duckduckgo",
                            "score": 1.5,
                        }
                    ]
                },
            )
        )
        provider = SearXNGProvider(
            base_url="http://searxng:8080",
            health_registry=registry,
            backoff_base_s=0.01,
        )
        outcome = await provider.search("httpx", category=SearchCategory.CODE, limit=5)

    assert route.called
    assert outcome.success is True
    assert len(outcome.results) == 1
    assert outcome.results[0].url == "https://www.python-httpx.org/"
    assert outcome.results[0].source_provider == "searxng"
    assert outcome.results[0].raw_score == 1.5

    with respx.mock:
        respx.get("http://searxng:8080/search").mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        empty_out = await provider.search("obscure query")
    assert empty_out.success is True
    assert empty_out.results == []


@pytest.mark.asyncio
async def test_searxng_malformed_and_5xx_and_health() -> None:
    """SearXNG isolates malformed JSON, retries 5xx, and reports health_check."""
    with respx.mock:
        respx.get("http://searxng:8080/search").mock(
            return_value=httpx.Response(200, text="not-json")
        )
        provider = SearXNGProvider(base_url="http://searxng:8080", max_retries=0)
        bad = await provider.search("q")
    assert bad.success is False
    assert bad.error_kind == NetworkErrorKind.PARSE_ERROR

    with respx.mock:
        respx.get("http://searxng:8080/search").mock(return_value=httpx.Response(503))
        provider_5xx = SearXNGProvider(
            base_url="http://searxng:8080",
            max_retries=1,
            backoff_base_s=0.01,
        )
        out_5xx = await provider_5xx.search("q")
    assert out_5xx.success is False
    assert out_5xx.error_kind == NetworkErrorKind.HTTP_STATUS

    with respx.mock:
        respx.get("http://searxng:8080/healthz").mock(return_value=httpx.Response(200))
        assert await provider_5xx.health_check() is True


@pytest.mark.asyncio
async def test_wikipedia_valid_429_and_timeout() -> None:
    """Wikipedia strips HTML snippet tags, retries 429, and handles timeouts."""
    with respx.mock:
        respx.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {
                                "title": "BM25 ranking",
                                "pageid": 42,
                                "snippet": (
                                    '<span class="searchmatch">BM25</span> is a ranking function.'
                                ),
                                "timestamp": "2026-02-01T00:00:00Z",
                            }
                        ]
                    }
                },
            )
        )
        wiki = WikipediaProvider(backoff_base_s=0.01)
        out = await wiki.search("BM25")

    assert out.success is True
    assert out.results[0].url == "https://en.wikipedia.org/wiki/BM25_ranking"
    assert out.results[0].snippet == "BM25 is a ranking function."

    with respx.mock:
        respx.get("https://en.wikipedia.org/w/api.php").mock(
            side_effect=[
                httpx.Response(429),
                httpx.Response(200, json={"query": {"search": []}}),
            ]
        )
        out_retry = await wiki.search("BM25")
    assert out_retry.success is True
    assert out_retry.results == []

    with respx.mock:
        respx.get("https://en.wikipedia.org/w/api.php").mock(
            side_effect=httpx.ConnectTimeout("connect timed out")
        )
        wiki_to = WikipediaProvider(max_retries=0)
        out_to = await wiki_to.search("BM25")
    assert out_to.success is False
    assert out_to.error_kind == NetworkErrorKind.CONNECT_TIMEOUT
