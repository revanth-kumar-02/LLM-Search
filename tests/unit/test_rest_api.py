"""Comprehensive unit/integration tests for FastAPI REST API (Phase 6)."""

import asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.api.app import create_app
from src.api.auth import verify_api_key_constant_time
from src.api.rate_limit import InMemoryRateLimiter
from src.cache.sqlite_cache import SQLiteCache
from src.config.settings import Settings
from src.core.engine import SearchEngine
from src.core.models import (
    CircuitState,
    NetworkErrorKind,
    ProviderResult,
    QuotaInfo,
    SearchCategory,
)
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.monitoring.health import ProviderHealthRegistry
from src.providers.base import BaseSearchProvider

_HTML_DOC = (
    "<html><head><title>API Test Page</title></head>"
    "<body><main><h1>Title</h1><p>Clean extracted body content for REST read test.</p>"
    "</main></body></html>"
)


class _StubProvider(BaseSearchProvider):
    def __init__(self, name: str, categories: set[SearchCategory], fn, **kwargs) -> None:
        self.name = name
        self.supported_categories = categories
        self._fn = fn
        super().__init__(**kwargs)

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        return await self._fn(query, category, limit)


def _make_test_engine(
    tmp_path: Path,
    providers: dict[str, BaseSearchProvider] | None = None,
    settings: Settings | None = None,
) -> tuple[SearchEngine, ProviderHealthRegistry, ContentExtractor]:
    cfg = settings or Settings(
        _env_file=None,
        api_keys="secret-key-1,secret-key-2",
        rate_limit_rpm=10,
        cache_db_path=str(tmp_path / "cache.db"),
    )
    registry = ProviderHealthRegistry()

    async def ok_fn(q, cat, limit):
        return [
            ProviderResult(
                title="Result Title",
                url="https://example.com/article",
                snippet="Discovery snippet for result.",
                source_provider="searxng",
            )
        ], QuotaInfo(limit=100, remaining=95)

    provs = providers or {
        "searxng": _StubProvider(
            "searxng", set(SearchCategory), ok_fn, health_registry=registry
        ),
        "wikipedia": _StubProvider(
            "wikipedia",
            {SearchCategory.GENERAL, SearchCategory.ACADEMIC},
            ok_fn,
            health_registry=registry,
        ),
        "github": _StubProvider(
            "github", {SearchCategory.CODE, SearchCategory.GENERAL}, ok_fn, health_registry=registry
        ),
        "stackexchange": _StubProvider(
            "stackexchange",
            {SearchCategory.CODE, SearchCategory.GENERAL},
            ok_fn,
            health_registry=registry,
        ),
        "crossref": _StubProvider(
            "crossref", {SearchCategory.ACADEMIC}, ok_fn, health_registry=registry
        ),
        "arxiv": _StubProvider(
            "arxiv", {SearchCategory.ACADEMIC}, ok_fn, health_registry=registry
        ),
    }

    def fetch_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=_HTML_DOC)

    fetcher = SafeFetcher(transport=httpx.MockTransport(fetch_handler))
    extractor = ContentExtractor(max_workers=2)
    cache = SQLiteCache(db_path=str(tmp_path / "cache.db"))
    engine = SearchEngine(
        providers=provs,
        settings=cfg,
        fetcher=fetcher,
        extractor=extractor,
        cache=cache,
    )
    return engine, registry, extractor


@pytest.mark.asyncio
async def test_all_seven_endpoints_and_auth_variants(tmp_path: Path) -> None:
    """All 7 endpoints work with X-API-Key and Bearer auth; health requires no auth."""
    engine, registry, extractor = _make_test_engine(tmp_path)
    cfg = engine.settings
    app = create_app(settings=cfg, engine=engine, health_registry=registry)
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                # 1. /health unauthenticated
                h = await client.get("/api/v1/health")
                assert h.status_code == 200
                assert h.json()["liveness"] is True
                assert h.json()["readiness"] is True
                assert h.json()["cache_ready"] is True

                # 2-5. Search endpoints (quick + deep, X-API-Key + Bearer)
                with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                    r_search = await client.get(
                        "/api/v1/search",
                        params={"q": "python", "mode": "quick"},
                        headers={"X-API-Key": "secret-key-1", "X-Request-ID": "req-abc-123"},
                    )
                    assert r_search.status_code == 200
                    assert r_search.headers["X-Request-ID"] == "req-abc-123"
                    assert r_search.json()["request_id"] == "req-abc-123"

                    r_news = await client.get(
                        "/api/v1/news",
                        params={"q": "release", "mode": "deep"},
                        headers={"Authorization": "Bearer secret-key-2"},
                    )
                    assert r_news.status_code == 200
                    assert r_news.json()["mode"] == "deep"

                    r_code = await client.get(
                        "/api/v1/code",
                        params={"q": "httpx"},
                        headers={"X-API-Key": "secret-key-1"},
                    )
                    assert r_code.status_code == 200

                    r_acad = await client.get(
                        "/api/v1/academic",
                        params={"q": "bm25"},
                        headers={"X-API-Key": "secret-key-1"},
                    )
                    assert r_acad.status_code == 200

                    # 6. /read endpoint
                    r_read = await client.get(
                        "/api/v1/read",
                        params={"url": "https://example.com/article", "max_tokens": 500},
                        headers={"X-API-Key": "secret-key-1"},
                    )
                    assert r_read.status_code == 200
                    read_body = r_read.json()
                    assert read_body["untrusted_content"] is True
                    assert read_body["title"] in {"Title", "API Test Page"}
                    assert len(read_body["chunks"]) == 1

                # 7. /providers endpoint
                r_prov = await client.get(
                    "/api/v1/providers",
                    headers={"X-API-Key": "secret-key-1"},
                )
                assert r_prov.status_code == 200
                assert len(r_prov.json()["providers"]) == 6
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_authentication_failures_and_constant_time_check(tmp_path: Path) -> None:
    """Missing/invalid keys and empty production key config fail closed with 401."""
    assert verify_api_key_constant_time("secret-key-1", ["secret-key-1", "k2"]) is not None
    assert verify_api_key_constant_time("wrong", ["secret-key-1", "k2"]) is None

    engine, registry, extractor = _make_test_engine(tmp_path)
    app = create_app(settings=engine.settings, engine=engine, health_registry=registry)

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                r_missing = await client.get("/api/v1/search", params={"q": "test"})
                assert r_missing.status_code == 401
                assert r_missing.json()["error"]["code"] == "UNAUTHORIZED"

                r_bad = await client.get(
                    "/api/v1/providers",
                    headers={"Authorization": "Bearer wrong-key"},
                )
                assert r_bad.status_code == 401
    finally:
        extractor.shutdown()

    # Production fail-closed when api_keys is empty.
    prod_cfg = Settings(
        _env_file=None,
        app_env="production",
        api_keys="",
        cache_db_path=str(tmp_path / "prod.db"),
    )
    engine2, reg2, ext2 = _make_test_engine(tmp_path, settings=prod_cfg)
    prod_app = create_app(settings=prod_cfg, engine=engine2, health_registry=reg2)
    try:
        async with prod_app.router.lifespan_context(prod_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=prod_app), base_url="http://test"
            ) as client:
                r_prod = await client.get(
                    "/api/v1/search", params={"q": "test"}, headers={"X-API-Key": "anything"}
                )
                assert r_prod.status_code == 401
                # OpenAPI disabled in production.
                assert (await client.get("/openapi.json")).status_code == 404
    finally:
        ext2.shutdown()


@pytest.mark.asyncio
async def test_validation_rate_limit_and_ssrf_errors(tmp_path: Path) -> None:
    """Validation errors, rate limiting (429 + Retry-After), and SSRF return structured JSON."""
    cfg = Settings(
        _env_file=None,
        api_keys="k1,k-val",
        rate_limit_rpm=2,
        cache_db_path=str(tmp_path / "cache.db"),
    )
    engine, registry, extractor = _make_test_engine(tmp_path, settings=cfg)
    app = create_app(settings=cfg, engine=engine, health_registry=registry)

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                # Validation errors (422) using k-val
                assert (
                    await client.get(
                        "/api/v1/search", params={"q": ""}, headers={"X-API-Key": "k-val"}
                    )
                ).status_code == 422
                assert (
                    await client.get(
                        "/api/v1/search",
                        params={"q": "ok", "page": 0},
                        headers={"X-API-Key": "k-val"},
                    )
                ).status_code == 422

                # /read SSRF blocked (400) using k1 (1st of 2 rpm)
                r_ssrf = await client.get(
                    "/api/v1/read",
                    params={"url": "http://127.0.0.1:8080/secret"},
                    headers={"X-API-Key": "k1"},
                )
                assert r_ssrf.status_code == 400
                assert r_ssrf.json()["error"]["code"] == "SSRF_BLOCKED"

                # Rate limit exceeded (429 + Retry-After): 2nd ok, 3rd 429.
                r_ok = await client.get("/api/v1/providers", headers={"X-API-Key": "k1"})
                assert r_ok.status_code == 200
                r_429 = await client.get("/api/v1/providers", headers={"X-API-Key": "k1"})
                assert r_429.status_code == 429
                assert int(r_429.headers["Retry-After"]) >= 1
                assert r_429.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    finally:
        extractor.shutdown()


def test_rate_limiter_memory_bounded() -> None:
    """InMemoryRateLimiter evicts oldest keys beyond max_tracked_keys."""
    limiter = InMemoryRateLimiter(rpm=5, max_tracked_keys=3)
    for i in range(10):
        allowed, _ = limiter.check(f"key-{i}", now=100.0)
        assert allowed is True
    assert limiter.tracked_key_count == 3


@pytest.mark.asyncio
async def test_partial_and_all_provider_failures_and_sanitized_status(tmp_path: Path) -> None:
    """Partial/all provider failures return 200 with flags; /providers redacts raw IPs."""
    registry = ProviderHealthRegistry()

    async def fail_fn(q, cat, limit):
        raise httpx.ConnectTimeout("Failed connecting to 10.0.0.5:8080")

    async def ok_fn(q, cat, limit):
        return [
            ProviderResult(
                title="Wiki",
                url="https://en.wikipedia.org/wiki/Test",
                snippet="Wiki snippet",
                source_provider="wikipedia",
            )
        ], None

    provs = {
        "searxng": _StubProvider(
            "searxng", {SearchCategory.GENERAL}, fail_fn, max_retries=0, health_registry=registry
        ),
        "wikipedia": _StubProvider(
            "wikipedia", {SearchCategory.GENERAL}, ok_fn, max_retries=0, health_registry=registry
        ),
    }
    registry.record_failure(
        "searxng",
        NetworkErrorKind.CONNECT_TIMEOUT,
        "Failed connecting to 10.0.0.5:8080",
        10.0,
        CircuitState.CLOSED,
        1,
    )

    engine, _, extractor = _make_test_engine(tmp_path, providers=provs)
    engine.fetcher = None  # Use snippet mode for fast failure test
    app = create_app(settings=engine.settings, engine=engine, health_registry=registry)

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                r = await client.get(
                    "/api/v1/search",
                    params={"q": "general topic"},
                    headers={"X-API-Key": "secret-key-1"},
                )
                assert r.status_code == 200
                body = r.json()
                assert body["partial_failure"] is True
                assert body["total_results"] == 1

                # /providers redacts internal IPs
                p_resp = await client.get(
                    "/api/v1/providers", headers={"X-API-Key": "secret-key-1"}
                )
                assert p_resp.status_code == 200
                sx = next(p for p in p_resp.json()["providers"] if p["name"] == "searxng")
                assert "10.0.0.5" not in (sx["last_error"] or "")
                assert "[redacted-ip]" in (sx["last_error"] or "")

                # OpenAPI schema in dev/test includes securitySchemes
                oa = await client.get("/openapi.json")
                assert oa.status_code == 200
                assert "APIKeyHeader" in oa.json()["components"]["securitySchemes"]
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_unhandled_exception_returns_500_without_leaking_details(tmp_path: Path) -> None:
    """Unhandled exceptions produce structured 500 ErrorResponse without stack trace leaks."""
    engine, registry, extractor = _make_test_engine(tmp_path)

    async def boom(*args, **kwargs):
        raise RuntimeError("secret-db-password-leak")

    engine.search = boom  # type: ignore[method-assign]
    app = create_app(settings=engine.settings, engine=engine, health_registry=registry)

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as client:
                r = await client.get(
                    "/api/v1/search",
                    params={"q": "boom"},
                    headers={"X-API-Key": "secret-key-1"},
                )
                assert r.status_code == 500
                data = r.json()
                assert data["error"]["code"] == "INTERNAL_ERROR"
                assert "secret-db-password-leak" not in r.text
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_default_lifespan_initializes_and_closes_cleanly(tmp_path: Path) -> None:
    """Default create_app lifespan initializes engine, cache, and closes resources cleanly."""
    cfg = Settings(
        _env_file=None,
        api_keys="k1",
        cache_db_path=str(tmp_path / "life.db"),
    )
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        assert app.state.engine is not None
        assert app.state.engine.cache is not None
        assert app.state.engine.cache._conn is not None
    # After shutdown, cache connection is closed.
    assert app.state.engine.cache._conn is None
