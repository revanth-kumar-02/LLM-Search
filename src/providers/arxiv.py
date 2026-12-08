"""arXiv Atom XML API search provider adapter using defusedxml and polite pacing."""

import asyncio
import time
from datetime import UTC, datetime

import defusedxml.ElementTree as DefusedET
import httpx

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider

_ATOM_NS = "{http://www.w3.org/2005/Atom}"


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class ArxivProvider(BaseSearchProvider):
    """Discovery adapter for arXiv export Atom XML API."""

    name = "arxiv"
    supported_categories = {SearchCategory.ACADEMIC, SearchCategory.CODE}

    def __init__(
        self,
        api_url: str = "https://export.arxiv.org/api/query",
        min_interval_s: float = 3.0,
        user_agent: str = "LLMSearch/0.1 (self-hosted)",
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_url = api_url
        self.min_interval_s = max(0.0, min_interval_s)
        self.user_agent = user_agent
        self._client = client
        self._pace_lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def _respect_pacing(self) -> None:
        if self.min_interval_s <= 0:
            return
        async with self._pace_lock:
            now = time.monotonic()
            if self._last_request_at is not None:
                wait_s = self.min_interval_s - (now - self._last_request_at)
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
            self._last_request_at = time.monotonic()

    async def _get(self, params: dict[str, str | int]) -> httpx.Response:
        await self._respect_pacing()
        headers = {"User-Agent": self.user_agent}
        if self._client is not None:
            resp = await self._client.get(
                self.api_url,
                params=params,
                headers=headers,
                timeout=self.timeout_s,
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(self.api_url, params=params, headers=headers)
        resp.raise_for_status()
        return resp

    async def _execute_search(
        self,
        query: str,
        category: SearchCategory,
        limit: int,
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max(1, min(limit, 20)),
        }
        resp = await self._get(params)
        try:
            root = DefusedET.fromstring(resp.text)
        except Exception as exc:
            raise ValueError(f"Malformed arXiv Atom XML response: {exc}") from exc

        results: list[ProviderResult] = []
        for entry in root.findall(f"{_ATOM_NS}entry")[:limit]:
            id_el = entry.find(f"{_ATOM_NS}id")
            title_el = entry.find(f"{_ATOM_NS}title")
            summary_el = entry.find(f"{_ATOM_NS}summary")
            published_el = entry.find(f"{_ATOM_NS}published")

            url = id_el.text.strip() if id_el is not None and id_el.text else None
            if not url:
                continue

            title = (
                " ".join(title_el.text.split())
                if title_el is not None and title_el.text
                else url
            )
            snippet = (
                " ".join(summary_el.text.split())
                if summary_el is not None and summary_el.text
                else ""
            )
            authors = [
                name_el.text.strip()
                for author_el in entry.findall(f"{_ATOM_NS}author")
                if (name_el := author_el.find(f"{_ATOM_NS}name")) is not None and name_el.text
            ]

            results.append(
                ProviderResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    published_at=_parse_iso_datetime(
                        published_el.text if published_el is not None else None
                    ),
                    source_provider=self.name,
                    metadata={"authors": authors},
                )
            )
        return results, None

    async def health_check(self) -> bool:
        """Verify arXiv export API reachability."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get({"search_query": "all:electron", "max_results": 1})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
