"""Phase 5 end-to-end SearchEngine integration, cache, and extraction-queue tests."""

import asyncio
import socket
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.cache.sqlite_cache import SQLiteCache
from src.config.settings import Settings
from src.core.engine import SearchEngine
from src.core.models import (
    ExtractionStatus,
    ProviderResult,
    QuotaInfo,
    SearchCategory,
    SearchMode,
    SearchRequest,
)
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.providers.base import BaseSearchProvider

_HTML_A = (
    "<html><head><title>SafeFetcher Docs</title></head><body><main>"
    "<h1>SafeFetcher</h1>"
    "<p>SafeFetcher._resolve_and_pin pins the validated IP address and preserves Host.</p>"
    "</main></body></html>"
)


class _CountingProvider(BaseSearchProvider):
    name = "searxng"
    supported_categories = {SearchCategory.GENERAL, SearchCategory.CODE}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        self.calls += 1
        return [
            ProviderResult(
                title="SafeFetcher Docs",
                url="https://docs.example.com/safefetcher",
                snippet="Fallback snippet for SafeFetcher",
                source_provider="searxng",
            ),
            ProviderResult(
                title="Blocked Local",
                url="http://127.0.0.1/private",
                snippet="Fallback snippet for blocked URL",
                source_provider="searxng",
            ),
        ], None


@pytest.mark.asyncio
async def test_full_pipeline_with_chunking_bm25_packing_and_cache(tmp_path: Path) -> None:
    """Full SearchEngine pipeline extracts, chunks, BM25-ranks, packs, and caches results."""
    cache = SQLiteCache(db_path=str(tmp_path / "cache.db"))
    await cache.initialize()

    fetch_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal fetch_calls
        fetch_calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=_HTML_A)

    provider = _CountingProvider()
    fetcher = SafeFetcher(transport=httpx.MockTransport(handler))
    extractor = ContentExtractor(max_workers=2)
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    try:
        engine = SearchEngine(
            providers={"searxng": provider},
            settings=Settings(_env_file=None, default_max_tokens=500, default_max_chars=1500),
            fetcher=fetcher,
            extractor=extractor,
            cache=cache,
        )
        loop = asyncio.get_running_loop()
        with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
            resp1 = await engine.search(
                SearchRequest(query="SafeFetcher._resolve_and_pin", mode=SearchMode.DEEP),
                infer_category=False,
            )
            # Second identical search hits search_cache without calling provider or fetcher again.
            resp2 = await engine.search(
                SearchRequest(query="SafeFetcher._resolve_and_pin", mode=SearchMode.DEEP),
                infer_category=False,
            )

        assert resp1.total_results == 2
        assert resp1.token_estimate <= int(500 * 0.9)
        assert resp1.char_count <= 1500
        assert any(r.extraction_status == ExtractionStatus.EXTRACTED for r in resp1.results)
        assert any(r.extraction_status == ExtractionStatus.SNIPPET_FALLBACK for r in resp1.results)
        assert all(r.untrusted_content is True for r in resp1.results)

        assert provider.calls == 2  # 2 deep queries on first call, 0 on cached second call
        assert fetch_calls == 1
        assert "cache_hit" in resp2.timings_ms
    finally:
        extractor.shutdown()
        await cache.close()


@pytest.mark.asyncio
async def test_extraction_timeout_prevents_unbounded_queue_growth() -> None:
    """Timed-out sync workers hold their semaphore slots until exit, rejecting excess jobs."""
    extractor = ContentExtractor(max_workers=1, max_queued=0, extraction_timeout_s=0.03)
    extractor._extract_sync = lambda *a, **kw: time.sleep(0.25)  # type: ignore[method-assign]
    try:
        # First call occupies the single worker and times out after 30ms.
        doc1 = await extractor.extract(b"<html></html>", "https://example.com/1")
        assert doc1.extraction_status == ExtractionStatus.SNIPPET_FALLBACK
        assert "extraction_timeout" in doc1.warnings

        # Second call arrives while worker is still busy -> rejected immediately as queue_full.
        doc2 = await extractor.extract(b"<html></html>", "https://example.com/2")
        assert doc2.extraction_status == ExtractionStatus.SNIPPET_FALLBACK
        assert "extraction_queue_full" in doc2.warnings
    finally:
        await asyncio.sleep(0.3)
        extractor.shutdown()
