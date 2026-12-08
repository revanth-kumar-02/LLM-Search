"""Unit tests for SearchAggregator, SearchEngine, failover, concurrency, and Retry-After."""

import asyncio
import time

import httpx
import pytest
from src.config.settings import Settings
from src.core.engine import SearchEngine
from src.core.models import (
    CircuitState,
    NetworkErrorKind,
    ProviderResult,
    QuotaInfo,
    SearchCategory,
    SearchMode,
    SearchRequest,
)
from src.providers.base import BaseSearchProvider


class _MockProvider(BaseSearchProvider):
    def __init__(self, name: str, categories: set[SearchCategory], fn, **kwargs) -> None:
        self.name = name
        self.supported_categories = categories
        self._fn = fn
        super().__init__(**kwargs)

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        return await self._fn(query, category, limit)


@pytest.mark.asyncio
async def test_parallel_execution_and_partial_failure_resilience() -> None:
    """One provider failing/timing out still returns partial results from healthy providers."""
    started_times: list[float] = []

    async def slow_fail(q, cat, limit):
        started_times.append(time.monotonic())
        await asyncio.sleep(0.2)
        return [], None

    async def healthy(q, cat, limit):
        started_times.append(time.monotonic())
        await asyncio.sleep(0.05)
        return [
            ProviderResult(
                title="FastAPI Docs",
                url="https://fastapi.tiangolo.com/",
                snippet="FastAPI framework",
                source_provider="wikipedia",
            )
        ], None

    providers = {
        "searxng": _MockProvider(
            "searxng",
            {SearchCategory.GENERAL},
            slow_fail,
            timeout_s=0.04,
            max_retries=0,
        ),
        "wikipedia": _MockProvider(
            "wikipedia",
            {SearchCategory.GENERAL},
            healthy,
            timeout_s=1.0,
            max_retries=0,
        ),
    }

    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))
    resp = await engine.search(SearchRequest(query="fastapi", mode=SearchMode.QUICK))

    # Both providers launched concurrently.
    assert len(started_times) == 2
    assert abs(started_times[0] - started_times[1]) < 0.04

    assert resp.partial_failure is True
    assert len(resp.provider_warnings) == 1
    assert "searxng" in resp.provider_warnings[0]
    assert resp.total_results == 1
    assert resp.results[0].source_provider == "wikipedia"
    assert resp.results[0].contributing_providers == ["wikipedia"]


@pytest.mark.asyncio
async def test_fallback_provider_triggered_when_primary_fails() -> None:
    """When primary providers all fail, fallback providers execute and supply results."""
    async def fail_fn(q, cat, limit):
        raise httpx.ConnectTimeout("timeout")

    async def fallback_ok(q, cat, limit):
        return [
            ProviderResult(
                title="Fallback Hit",
                url="https://stackoverflow.com/questions/99",
                snippet="Answer from fallback",
                source_provider="stackexchange",
            )
        ], None

    providers = {
        "searxng": _MockProvider(
            "searxng", {SearchCategory.GENERAL}, fail_fn, max_retries=0
        ),
        "wikipedia": _MockProvider(
            "wikipedia", {SearchCategory.GENERAL}, fail_fn, max_retries=0
        ),
        "stackexchange": _MockProvider(
            "stackexchange", {SearchCategory.GENERAL, SearchCategory.CODE}, fallback_ok
        ),
    }

    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))
    resp = await engine.search(
        SearchRequest(query="general topic", category=SearchCategory.GENERAL),
        infer_category=False,
    )

    assert resp.partial_failure is True
    assert resp.total_results == 1
    assert resp.results[0].source_provider == "stackexchange"


@pytest.mark.asyncio
async def test_all_providers_fail_returns_empty_gracefully() -> None:
    """If every primary and fallback provider fails, SearchEngine returns 0 results cleanly."""
    async def fail_fn(q, cat, limit):
        raise httpx.ReadTimeout("read timeout")

    providers = {
        "searxng": _MockProvider("searxng", {SearchCategory.NEWS}, fail_fn, max_retries=0),
        "wikipedia": _MockProvider("wikipedia", {SearchCategory.NEWS}, fail_fn, max_retries=0),
    }

    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))
    resp = await engine.search(
        SearchRequest(query="breaking news", category=SearchCategory.NEWS),
        infer_category=False,
    )

    assert resp.partial_failure is True
    assert resp.total_results == 0
    assert resp.results == []
    assert len(resp.provider_warnings) == 2


@pytest.mark.asyncio
async def test_empty_results_do_not_mark_partial_failure() -> None:
    """Empty results from healthy providers are distinct from provider unavailability."""
    async def empty_ok(q, cat, limit):
        return [], None

    providers = {
        "searxng": _MockProvider("searxng", {SearchCategory.GENERAL}, empty_ok),
        "wikipedia": _MockProvider("wikipedia", {SearchCategory.GENERAL}, empty_ok),
    }

    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))
    resp = await engine.search(
        SearchRequest(query="nonexistentxyz123"),
        infer_category=False,
    )

    assert resp.partial_failure is False
    assert resp.provider_warnings == []
    assert resp.total_results == 0
    assert resp.results == []


@pytest.mark.asyncio
async def test_circuit_breaker_skips_open_provider_in_engine() -> None:
    """Engine skips providers whose circuit breaker is OPEN and records warning."""
    calls = {"searxng": 0}

    async def searxng_fail(q, cat, limit):
        calls["searxng"] += 1
        raise httpx.ReadTimeout("timeout")

    async def wiki_ok(q, cat, limit):
        return [
            ProviderResult(
                title="Wiki",
                url="https://en.wikipedia.org/wiki/Test",
                snippet="Wiki snippet",
                source_provider="wikipedia",
            )
        ], None

    providers = {
        "searxng": _MockProvider(
            "searxng",
            {SearchCategory.GENERAL},
            searxng_fail,
            max_retries=0,
            failure_threshold=1,
            recovery_timeout_s=60.0,
        ),
        "wikipedia": _MockProvider("wikipedia", {SearchCategory.GENERAL}, wiki_ok),
    }

    engine = SearchEngine(providers=providers, settings=Settings(_env_file=None))

    # First search trips searxng's circuit breaker.
    await engine.search(SearchRequest(query="test"), infer_category=False)
    assert providers["searxng"].circuit_breaker.state == CircuitState.OPEN
    assert calls["searxng"] == 1

    # Second search skips searxng without calling _execute_search.
    resp2 = await engine.search(SearchRequest(query="test"), infer_category=False)
    assert calls["searxng"] == 1
    assert any("circuit_open" in w for w in resp2.provider_warnings)
    assert resp2.total_results == 1


@pytest.mark.asyncio
async def test_retry_after_header_exceeding_timeout_fast_fails() -> None:
    """Retry-After larger than provider timeout_s aborts retries instead of stalling."""
    req = httpx.Request("GET", "https://api.example.com")
    resp_429 = httpx.Response(429, headers={"Retry-After": "120"}, request=req)
    attempts = 0

    async def rate_limited(q, cat, limit):
        nonlocal attempts
        attempts += 1
        raise httpx.HTTPStatusError("429", request=req, response=resp_429)

    provider = _MockProvider(
        "searxng",
        {SearchCategory.GENERAL},
        rate_limited,
        timeout_s=1.0,
        max_retries=2,
    )
    out = await provider.search("q")
    assert out.success is False
    assert out.error_kind == NetworkErrorKind.RATE_LIMITED
    assert attempts == 1
