"""Shared MCP tool service supporting direct SearchEngine and REST-backed stdio."""

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from src.core.engine import SearchEngine
from src.core.models import (
    ProviderHealthSnapshot,
    ReadResponse,
    SearchCategory,
    SearchMode,
    SearchRequest,
    SearchResponse,
)
from src.fetcher.ssrf import SSRFError
from src.mcp_server.schemas import McpStatusOutput, ReadToolInput, SearchToolInput
from src.monitoring.health import ProviderHealthRegistry
from src.monitoring.logging import get_logger

logger = get_logger(__name__)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")


def _sanitize_error(msg: str) -> str:
    return _IP_RE.sub("[redacted-ip]", msg)[:240]


class ToolBackend(ABC):
    """Backend abstraction so HTTP MCP uses SearchEngine and stdio can route via REST."""

    @abstractmethod
    async def search(
        self,
        req: SearchRequest,
        infer_category: bool,
    ) -> SearchResponse:
        """Execute a search request."""

    @abstractmethod
    async def read(self, url: str, max_tokens: int, max_chars: int) -> ReadResponse:
        """Fetch and extract a single URL."""

    @abstractmethod
    async def status(self) -> McpStatusOutput:
        """Return sanitized service and provider health status."""


class EngineToolBackend(ToolBackend):
    """Direct in-process backend sharing FastAPI's SearchEngine and SQLite writer."""

    def __init__(
        self,
        engine: SearchEngine,
        health_registry: ProviderHealthRegistry | None = None,
    ) -> None:
        self.engine = engine
        self.health_registry = health_registry

    async def search(
        self,
        req: SearchRequest,
        infer_category: bool,
    ) -> SearchResponse:
        return await self.engine.search(req, infer_category=infer_category)

    async def read(self, url: str, max_tokens: int, max_chars: int) -> ReadResponse:
        return await self.engine.read_url(url=url, max_tokens=max_tokens, max_chars=max_chars)

    async def status(self) -> McpStatusOutput:
        snaps: list[ProviderHealthSnapshot] = []
        if self.health_registry is not None:
            for s in self.health_registry.snapshots():
                snaps.append(
                    s.model_copy(
                        update={
                            "last_error": _sanitize_error(s.last_error)
                            if s.last_error
                            else None
                        }
                    )
                )
        return McpStatusOutput(status="ok", providers=snaps)


class RestToolBackend(ToolBackend):
    """REST-routed backend for stdio MCP processes (avoids competing SQLite writers)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 35.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._client = client

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    async def _get_json(self, path: str, params: dict[str, str | int]) -> dict:
        url = f"{self.base_url}{path}"
        if self._client is not None:
            resp = await self._client.get(
                url, params=params, headers=self._headers(), timeout=self.timeout_s
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(url, params=params, headers=self._headers())

        if resp.status_code == 401:
            raise PermissionError("Authentication failed against LLM Search REST API")
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After", "60")
            raise RuntimeError(f"Rate limit exceeded; retry after {retry_after}s")
        if resp.status_code == 400:
            data = resp.json()
            err = data.get("error", {}) if isinstance(data, dict) else {}
            raise ValueError(err.get("message", "Invalid request or blocked URL"))
        resp.raise_for_status()
        return resp.json()

    async def search(
        self,
        req: SearchRequest,
        infer_category: bool,
    ) -> SearchResponse:
        endpoint_map = {
            SearchCategory.GENERAL: "/api/v1/search",
            SearchCategory.NEWS: "/api/v1/news",
            SearchCategory.CODE: "/api/v1/code",
            SearchCategory.ACADEMIC: "/api/v1/academic",
        }
        path = endpoint_map.get(req.category, "/api/v1/search")
        params: dict[str, str | int] = {
            "q": req.query,
            "mode": req.mode.value,
            "page": req.page,
            "page_size": req.page_size,
        }
        if req.max_tokens is not None:
            params["max_tokens"] = req.max_tokens
        if req.max_chars is not None:
            params["max_chars"] = req.max_chars

        data = await self._get_json(path, params)
        return SearchResponse.model_validate(data)

    async def read(self, url: str, max_tokens: int, max_chars: int) -> ReadResponse:
        params: dict[str, str | int] = {
            "url": url,
            "max_tokens": max_tokens,
            "max_chars": max_chars,
        }
        data = await self._get_json("/api/v1/read", params)
        return ReadResponse.model_validate(data)

    async def status(self) -> McpStatusOutput:
        data = await self._get_json("/api/v1/providers", {})
        snaps = [
            ProviderHealthSnapshot.model_validate(p) for p in data.get("providers", [])
        ]
        return McpStatusOutput(status="ok", providers=snaps)


class SearchToolService:
    """Shared validation, execution, and sanitized error handling for all 6 MCP tools."""

    def __init__(self, backend_or_getter: ToolBackend | Callable[[], ToolBackend]) -> None:
        self._backend_or_getter = backend_or_getter

    @property
    def backend(self) -> ToolBackend:
        if callable(self._backend_or_getter):
            return self._backend_or_getter()
        return self._backend_or_getter

    async def _run_search(
        self,
        category: SearchCategory,
        infer_category: bool,
        query: str,
        mode: str = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        try:
            validated = SearchToolInput(
                query=query,
                mode=mode,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                max_chars=max_chars,
                page=page,
                page_size=page_size,
            )
            req = SearchRequest(
                query=validated.query,
                mode=SearchMode(validated.mode),
                category=category,
                max_tokens=validated.max_tokens,
                max_chars=validated.max_chars,
                page=validated.page,
                page_size=validated.page_size,
            )
            return await self.backend.search(req, infer_category=infer_category)
        except asyncio.CancelledError:
            raise
        except (ValidationError, ValueError, PermissionError, RuntimeError) as exc:
            raise ValueError(_sanitize_error(str(exc))) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("mcp_search_error", error=str(exc))
            raise RuntimeError("Search execution failed") from exc

    async def web_search(
        self,
        query: str,
        mode: str = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        """Execute general web search."""
        return await self._run_search(
            SearchCategory.GENERAL, True, query, mode, max_tokens, max_chars, page, page_size
        )

    async def web_news(
        self,
        query: str,
        mode: str = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        """Execute news search."""
        return await self._run_search(
            SearchCategory.NEWS, False, query, mode, max_tokens, max_chars, page, page_size
        )

    async def web_code_search(
        self,
        query: str,
        mode: str = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        """Execute technical/code search."""
        return await self._run_search(
            SearchCategory.CODE, False, query, mode, max_tokens, max_chars, page, page_size
        )

    async def web_academic_search(
        self,
        query: str,
        mode: str = "quick",
        max_tokens: int = 4000,
        max_chars: int = 12000,
        page: int = 1,
        page_size: int = 5,
    ) -> SearchResponse:
        """Execute academic search."""
        return await self._run_search(
            SearchCategory.ACADEMIC, False, query, mode, max_tokens, max_chars, page, page_size
        )

    async def web_read(
        self,
        url: str,
        max_tokens: int = 4000,
        max_chars: int = 12000,
    ) -> ReadResponse:
        """Fetch and extract a single URL via SafeFetcher."""
        try:
            validated = ReadToolInput(url=url, max_tokens=max_tokens, max_chars=max_chars)
            return await self.backend.read(
                url=validated.url,
                max_tokens=validated.max_tokens,
                max_chars=validated.max_chars,
            )
        except asyncio.CancelledError:
            raise
        except SSRFError as exc:
            raise ValueError(_sanitize_error(str(exc))) from exc
        except (ValidationError, ValueError, PermissionError, RuntimeError) as exc:
            raise ValueError(_sanitize_error(str(exc))) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("mcp_read_error", error=str(exc))
            raise RuntimeError("URL read failed") from exc

    async def web_search_status(self) -> McpStatusOutput:
        """Return sanitized provider health and service status."""
        try:
            return await self.backend.status()
        except asyncio.CancelledError:
            raise
        except (PermissionError, RuntimeError, ValueError) as exc:
            raise ValueError(_sanitize_error(str(exc))) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("mcp_status_error", error=str(exc))
            raise RuntimeError("Status lookup failed") from exc
