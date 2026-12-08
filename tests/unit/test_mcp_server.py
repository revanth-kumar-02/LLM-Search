"""Comprehensive Phase 7 tests for MCP tools, Streamable HTTP, stdio, and security."""

import asyncio
import io
import json
import socket
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.api.app import create_app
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
from src.mcp_server.server import create_mcp_server
from src.mcp_server.stdio import run_stdio_server
from src.mcp_server.tools import EngineToolBackend, RestToolBackend, SearchToolService
from src.monitoring.health import ProviderHealthRegistry
from src.monitoring.logging import configure_logging, get_logger
from src.providers.base import BaseSearchProvider

_HTML_DOC = (
    "<html><head><title>MCP Test Doc</title></head>"
    "<body><main><h1>MCP</h1><p>Extracted markdown content for MCP tests.</p>"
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


def _build_env(
    tmp_path: Path,
    providers: dict[str, BaseSearchProvider] | None = None,
    rpm: int = 20,
):
    cfg = Settings(
        _env_file=None,
        api_keys="mcp-secret-key",
        rate_limit_rpm=rpm,
        cache_db_path=str(tmp_path / "cache.db"),
    )
    registry = ProviderHealthRegistry()

    async def ok_fn(q, cat, limit):
        return [
            ProviderResult(
                title="MCP Result",
                url="https://example.com/mcp-doc",
                snippet="Discovery snippet for MCP.",
                source_provider="searxng",
            )
        ], QuotaInfo(limit=100, remaining=90)

    provs = providers or {
        "searxng": _StubProvider("searxng", set(SearchCategory), ok_fn, health_registry=registry),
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
        "arxiv": _StubProvider("arxiv", {SearchCategory.ACADEMIC}, ok_fn, health_registry=registry),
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
    return cfg, engine, registry, extractor


@pytest.mark.asyncio
async def test_mcp_tool_registration_schemas_and_all_six_tools(tmp_path: Path) -> None:
    """All 6 MCP tools register with schemas, execute via MCPServer, and preserve attribution."""
    _, engine, registry, extractor = _build_env(tmp_path)
    await engine.cache.initialize()  # type: ignore[union-attr]
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()

    try:
        service = SearchToolService(EngineToolBackend(engine, registry))
        mcp = create_mcp_server(service)

        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "web_search",
            "web_news",
            "web_code_search",
            "web_academic_search",
            "web_read",
            "web_search_status",
        }
        ws_tool = next(t for t in tools if t.name == "web_search")
        assert "query" in ws_tool.input_schema["properties"]
        assert "mode" in ws_tool.input_schema["properties"]

        with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
            for tool_name, mode in (
                ("web_search", "quick"),
                ("web_news", "deep"),
                ("web_code_search", "quick"),
                ("web_academic_search", "quick"),
            ):
                res = await mcp.call_tool(
                    tool_name,
                    {"query": "asyncio", "mode": mode, "max_tokens": 500, "max_chars": 1500},
                )
                structured = res.structured_content
                assert structured is not None
                assert structured["mode"] == mode
                assert structured["token_estimate"] <= 450
                assert structured["char_count"] <= 1500
                assert structured["results"][0]["untrusted_content"] is True
                assert structured["results"][0]["source_provider"] == "searxng"

            read_res = await mcp.call_tool(
                "web_read",
                {"url": "https://example.com/mcp-doc", "max_tokens": 500},
            )
            read_structured = read_res.structured_content
            assert read_structured is not None
            assert read_structured["untrusted_content"] is True
            assert len(read_structured["chunks"]) >= 1

        registry.record_failure(
            "searxng",
            NetworkErrorKind.CONNECT_TIMEOUT,
            "Failed connecting to 10.0.0.99:8080",
            12.0,
            CircuitState.CLOSED,
            1,
        )
        status_res = await mcp.call_tool("web_search_status", {})
        status_structured = status_res.structured_content
        assert status_structured is not None
        sx = next(p for p in status_structured["providers"] if p["name"] == "searxng")
        assert "10.0.0.99" not in (sx["last_error"] or "")
        assert "[redacted-ip]" in (sx["last_error"] or "")
        assert "mcp-secret-key" not in json.dumps(status_structured)
    finally:
        extractor.shutdown()
        await engine.cache.close()  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_mcp_validation_ssrf_and_provider_failures(tmp_path: Path) -> None:
    """MCP rejects invalid args/SSRF and handles partial & all-provider failures."""
    registry = ProviderHealthRegistry()

    async def fail_fn(q, cat, limit):
        raise httpx.ReadTimeout("timeout")

    async def ok_fn(q, cat, limit):
        return [
            ProviderResult(
                title="Wiki",
                url="https://en.wikipedia.org/wiki/MCP",
                snippet="Wiki fallback snippet.",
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
    _, engine, _, extractor = _build_env(tmp_path, providers=provs)
    engine.fetcher = None  # snippet mode

    try:
        service = SearchToolService(EngineToolBackend(engine, registry))

        with pytest.raises(ValueError):
            await service.web_search("   ")
        with pytest.raises(ValueError):
            await service.web_search("ok", mode="invalid")
        with pytest.raises(ValueError):
            await service.web_read("http://127.0.0.1:8080/secret")

        # Partial failure returns surviving results
        partial = await service.web_search("general topic")
        assert partial.partial_failure is True
        assert partial.total_results == 1

        # All-provider failure returns 0 results cleanly
        provs["wikipedia"]._fn = fail_fn  # type: ignore[attr-defined]
        all_fail = await service.web_news("breaking")
        assert all_fail.partial_failure is True
        assert all_fail.total_results == 0

        # Cancellation propagates cleanly
        async def cancelled_search(*args, **kwargs):
            raise asyncio.CancelledError

        engine.search = cancelled_search  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await service.web_search("cancel")
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_streamable_http_mcp_mounted_in_fastapi_with_auth_and_shared_cache(
    tmp_path: Path,
) -> None:
    """Streamable HTTP /mcp shares FastAPI SearchEngine/cache and enforces auth/rate limit."""
    cfg, engine, registry, extractor = _build_env(tmp_path, rpm=5)
    app = create_app(settings=cfg, engine=engine, health_registry=registry)
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
            ) as client:
                # 1. Unauthenticated /mcp rejected with 401
                unauth = await client.post(
                    "/mcp/",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={"Accept": "application/json, text/event-stream"},
                )
                assert unauth.status_code == 401

                # 2. Malformed JSON-RPC rejected cleanly (not 500)
                bad_json = await client.post(
                    "/mcp/",
                    content=b"{not-json",
                    headers={
                        "X-API-Key": "mcp-secret-key",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                assert bad_json.status_code in {400, 406, 422}

                # 3. tools/list over Streamable HTTP
                headers = {
                    "X-API-Key": "mcp-secret-key",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                }
                list_resp = await client.post(
                    "/mcp/",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers=headers,
                )
                assert list_resp.status_code == 200
                tools_data = list_resp.json()["result"]["tools"]
                assert {t["name"] for t in tools_data} >= {"web_search", "web_read"}

                # 4. tools/call web_search populates the shared SQLite cache
                with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                    call_resp = await client.post(
                        "/mcp/",
                        json={
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {
                                "name": "web_search",
                                "arguments": {"query": "shared cache test"},
                            },
                        },
                        headers=headers,
                    )
                    assert call_resp.status_code == 200
                    assert call_resp.json()["result"]["isError"] is False

                    # Subsequent REST call hits the exact same SQLiteCache populated by MCP!
                    rest_resp = await client.get(
                        "/api/v1/search",
                        params={"q": "shared cache test"},
                        headers={"X-API-Key": "mcp-secret-key"},
                    )
                    assert rest_resp.status_code == 200
                    assert "cache_hit" in rest_resp.json()["timings_ms"]

                # 5. Unconfigured Host header is rejected by MCP TransportSecuritySettings (421)
                bad_host = await client.post(
                    "/mcp/",
                    json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                    headers={**headers, "Host": "evil.example.com"},
                )
                assert bad_host.status_code == 421
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_mcp_allowed_hosts_permits_configured_private_hostname(tmp_path: Path) -> None:
    """MCP_ALLOWED_HOSTS allows configured private hostnames while blocking others."""
    cfg, engine, registry, extractor = _build_env(tmp_path)
    cfg = cfg.model_copy(update={"mcp_allowed_hosts": "127.0.0.1:*,llm-search.tailnet.ts.net:*"})
    app = create_app(settings=cfg, engine=engine, health_registry=registry)
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="https://llm-search.tailnet.ts.net",
            ) as client:
                ok_resp = await client.post(
                    "/mcp/",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={
                        "X-API-Key": "mcp-secret-key",
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                assert ok_resp.status_code == 200
    finally:
        extractor.shutdown()


@pytest.mark.asyncio
async def test_stdio_rest_backend_stdout_stderr_and_graceful_shutdown(tmp_path: Path) -> None:
    """RestToolBackend routes stdio calls through REST; logs go to stderr, not stdout."""
    cfg, engine, registry, extractor = _build_env(tmp_path)
    app = create_app(settings=cfg, engine=engine, health_registry=registry)
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as rest_client:
                backend = RestToolBackend(
                    base_url="http://test",
                    api_key="mcp-secret-key",
                    client=rest_client,
                )
                service = SearchToolService(backend)
                with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
                    s_out = await service.web_search("stdio proxy test")
                    assert s_out.results[0].untrusted_content is True
                    r_out = await service.web_read("https://example.com/mcp-doc")
                    assert r_out.title in {"MCP", "MCP Test Doc"}
                    st_out = await service.web_search_status()
                    assert st_out.status == "ok"

        # Verify stderr-only logging keeps stdout 100% clean for MCP frames.
        fake_out = io.StringIO()
        fake_err = io.StringIO()
        with patch.object(sys, "stdout", fake_out), patch.object(sys, "stderr", fake_err):
            configure_logging(log_level="INFO", json_logs=False, stream=sys.stderr)
            get_logger("test.stdio").info("stdio_diagnostic_event")
        assert fake_out.getvalue() == ""
        assert "stdio_diagnostic_event" in fake_err.getvalue()

        # Verify graceful shutdown on cancellation of run_stdio_server.
        with patch(
            "mcp.server.mcpserver.MCPServer.run_stdio_async",
            new=AsyncMock(side_effect=asyncio.CancelledError),
        ):
            await run_stdio_server(settings=cfg, standalone=False)
    finally:
        extractor.shutdown()
