"""FastAPI application factory, lifespan management, middleware, and error handlers."""

import re
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings

from src.api.auth import verify_api_key_constant_time
from src.api.rate_limit import InMemoryRateLimiter
from src.api.routes.search import router as search_router
from src.api.routes.system import router as system_router
from src.cache.sqlite_cache import SQLiteCache
from src.config.settings import Settings, get_settings
from src.core.engine import SearchEngine
from src.core.models import ErrorDetail, ErrorResponse
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.fetcher.ssrf import SSRFError
from src.mcp_server.server import create_mcp_server
from src.mcp_server.tools import EngineToolBackend, SearchToolService
from src.monitoring.health import ProviderHealthRegistry
from src.monitoring.logging import configure_logging, get_logger
from src.providers.arxiv import ArxivProvider
from src.providers.base import BaseSearchProvider
from src.providers.crossref import CrossrefProvider
from src.providers.github import GitHubProvider
from src.providers.searxng import SearXNGProvider
from src.providers.stackexchange import StackExchangeProvider
from src.providers.wikipedia import WikipediaProvider

logger = get_logger(__name__)
_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _build_providers(
    settings: Settings,
    registry: ProviderHealthRegistry,
    shared_client: httpx.AsyncClient,
) -> dict[str, BaseSearchProvider]:
    common = {
        "timeout_s": settings.provider_timeout_s,
        "failure_threshold": settings.cb_failure_threshold,
        "recovery_timeout_s": settings.cb_recovery_timeout_s,
        "health_registry": registry,
        "client": shared_client,
    }
    return {
        "searxng": SearXNGProvider(base_url=settings.searxng_base_url, **common),
        "wikipedia": WikipediaProvider(**common),
        "github": GitHubProvider(github_token=settings.github_token, **common),
        "crossref": CrossrefProvider(mailto=settings.crossref_mailto, **common),
        "arxiv": ArxivProvider(**common),
        "stackexchange": StackExchangeProvider(api_key=settings.stackexchange_key, **common),
    }


def _error_json(
    status_code: int,
    code: str,
    message: str,
    request_id: str | None = None,
    details: dict | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
            details=details or {},
        )
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    engine: SearchEngine | None = None,
    health_registry: ProviderHealthRegistry | None = None,
) -> FastAPI:
    """Create configured FastAPI application without triggering network calls on import."""
    cfg = settings or get_settings()
    is_prod = cfg.app_env == "production"

    app_ref: dict[str, FastAPI] = {}

    def _get_mcp_backend() -> EngineToolBackend:
        current_app = app_ref["app"]
        return EngineToolBackend(
            engine=current_app.state.engine,
            health_registry=getattr(current_app.state, "health_registry", None),
        )

    mcp_service = SearchToolService(_get_mcp_backend)
    mcp_server = create_mcp_server(mcp_service)
    raw_hosts = cfg.parsed_mcp_allowed_hosts or ["127.0.0.1:*", "localhost:*"]
    allowed_hosts: list[str] = []
    for h in raw_hosts:
        if h not in allowed_hosts:
            allowed_hosts.append(h)
        if h.endswith(":*"):
            bare = h[:-2]
            if bare and bare not in allowed_hosts:
                allowed_hosts.append(bare)
    allowed_origins = [f"http://{h}" for h in allowed_hosts] + [
        f"https://{h}" for h in allowed_hosts
    ]
    mcp_http_app = mcp_server.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(log_level=cfg.log_level, json_logs=is_prod)
        app.state.settings = cfg
        app.state.started_at = time.monotonic()
        app.state.rate_limiter = InMemoryRateLimiter(rpm=cfg.rate_limit_rpm)
        app.state.mcp_server = mcp_server

        owned_client: httpx.AsyncClient | None = None
        owned_cache: SQLiteCache | None = None
        owned_extractor: ContentExtractor | None = None
        owned_fetcher: SafeFetcher | None = None

        if engine is not None:
            app.state.engine = engine
            app.state.health_registry = health_registry or ProviderHealthRegistry()
            if engine.cache is not None and engine.cache._conn is None:
                await engine.cache.initialize()
                owned_cache = engine.cache
        else:
            registry = health_registry or ProviderHealthRegistry()
            limits = httpx.Limits(
                max_connections=cfg.http_pool_max_connections,
                max_keepalive_connections=min(10, cfg.http_pool_max_connections),
            )
            owned_client = httpx.AsyncClient(limits=limits, timeout=cfg.provider_timeout_s)
            providers = _build_providers(cfg, registry, owned_client)

            owned_cache = SQLiteCache(
                db_path=cfg.cache_db_path,
                max_mb=cfg.cache_max_mb,
                ttl_news_s=cfg.cache_ttl_news_s,
                ttl_web_s=cfg.cache_ttl_web_s,
                ttl_docs_s=cfg.cache_ttl_docs_s,
                cleanup_interval_s=cfg.cache_cleanup_interval_s,
            )
            await owned_cache.initialize()
            owned_cache.start_cleanup_loop()

            owned_fetcher = SafeFetcher(
                connect_timeout_s=cfg.fetch_connect_timeout_s,
                read_timeout_s=cfg.fetch_read_timeout_s,
                max_response_bytes=cfg.max_response_bytes,
                max_redirects=cfg.max_redirects,
                global_max_fetches=cfg.global_max_fetches,
                http_pool_max_connections=cfg.http_pool_max_connections,
            )
            owned_extractor = ContentExtractor(max_workers=cfg.extraction_workers)

            app.state.health_registry = registry
            app.state.engine = SearchEngine(
                providers=providers,
                settings=cfg,
                fetcher=owned_fetcher,
                extractor=owned_extractor,
                cache=owned_cache,
            )

        logger.info("app_started", env=cfg.app_env)
        try:
            async with mcp_server.session_manager.run():
                yield
        finally:
            if owned_cache is not None:
                await owned_cache.close()
            if owned_fetcher is not None:
                await owned_fetcher.close()
            if owned_extractor is not None:
                owned_extractor.shutdown()
            if owned_client is not None:
                await owned_client.aclose()
            logger.info("app_stopped")

    app = FastAPI(
        title="LLM Search API",
        version="0.1.0",
        description="Self-hosted, SSRF-safe, LLM-native web search and content extraction API.",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )
    app_ref["app"] = app

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        raw_id = request.headers.get("X-Request-ID", "").strip()
        req_id = raw_id if _SAFE_REQ_ID_RE.match(raw_id) else str(uuid.uuid4())
        request.state.request_id = req_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id)
        try:
            if request.url.path.startswith("/mcp"):
                configured = cfg.parsed_api_keys
                auth_header = request.headers.get("Authorization", "")
                bearer = auth_header[7:].strip() if auth_header.startswith("Bearer ") else None
                candidate = request.headers.get("X-API-Key") or bearer
                key_id = verify_api_key_constant_time(candidate or "", configured)
                if not configured or key_id is None:
                    return _error_json(
                        status.HTTP_401_UNAUTHORIZED,
                        "UNAUTHORIZED",
                        "Missing or invalid API key",
                        request_id=req_id,
                        headers={"WWW-Authenticate": "Bearer", "X-Request-ID": req_id},
                    )
                limiter: InMemoryRateLimiter = request.app.state.rate_limiter
                allowed, retry_after = limiter.check(key_id)
                if not allowed:
                    return _error_json(
                        status.HTTP_429_TOO_MANY_REQUESTS,
                        "RATE_LIMIT_EXCEEDED",
                        "Rate limit exceeded",
                        request_id=req_id,
                        headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                    )

            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            structlog.contextvars.clear_contextvars()

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return _error_json(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            "Request validation failed",
            request_id=req_id,
            details={"errors": exc.errors()},
        )

    @app.exception_handler(SSRFError)
    async def ssrf_exc_handler(request: Request, exc: SSRFError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return _error_json(
            status.HTTP_400_BAD_REQUEST,
            "SSRF_BLOCKED",
            str(exc) or "Blocked destination address or scheme",
            request_id=req_id,
        )

    @app.exception_handler(ValueError)
    async def value_exc_handler(request: Request, exc: ValueError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return _error_json(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_REQUEST",
            str(exc),
            request_id=req_id,
        )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        code_map = {
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            429: "RATE_LIMIT_EXCEEDED",
        }
        code = code_map.get(exc.status_code, "HTTP_ERROR")
        return _error_json(
            exc.status_code,
            code,
            str(exc.detail),
            request_id=req_id,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("unhandled_api_error", request_id=req_id, error=str(exc))
        return _error_json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "Internal server error",
            request_id=req_id,
        )

    app.include_router(search_router, prefix="/api/v1")
    app.include_router(system_router, prefix="/api/v1")
    app.mount("/mcp", mcp_http_app)
    return app
