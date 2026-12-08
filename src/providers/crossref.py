"""Crossref REST API academic search provider adapter."""

import html
import re
from datetime import UTC, datetime

import httpx

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider

_TAG_RE = re.compile(r"<[^>]+>")


def _clean_abstract(raw: str | None) -> str:
    if not raw:
        return ""
    return html.unescape(_TAG_RE.sub("", raw)).strip()


def _parse_date_parts(published: dict | None) -> datetime | None:
    if not isinstance(published, dict):
        return None
    parts_list = published.get("date-parts")
    if not isinstance(parts_list, list) or not parts_list or not isinstance(parts_list[0], list):
        return None
    parts = parts_list[0]
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        day = int(parts[2]) if len(parts) > 2 else 1
        return datetime(year, month, day, tzinfo=UTC)
    except (ValueError, IndexError, TypeError):
        return None


class CrossrefProvider(BaseSearchProvider):
    """Discovery adapter for Crossref Works API using Polite Pool User-Agent."""

    name = "crossref"
    supported_categories = {SearchCategory.ACADEMIC}

    def __init__(
        self,
        api_url: str = "https://api.crossref.org/works",
        mailto: str | None = None,
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_url = api_url
        self.mailto = mailto.strip() if isinstance(mailto, str) and mailto.strip() else None
        self._client = client

    @property
    def user_agent(self) -> str:
        """Return Crossref Polite Pool User-Agent when mailto is configured."""
        if self.mailto:
            return f"LLMSearch/0.1 (mailto:{self.mailto})"
        return "LLMSearch/0.1 (self-hosted)"

    async def _get(self, params: dict[str, str | int]) -> httpx.Response:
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
        params: dict[str, str | int] = {
            "query": query,
            "rows": max(1, min(limit, 20)),
            "select": "DOI,title,URL,abstract,published,score",
        }
        resp = await self._get(params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"Malformed Crossref JSON response: {exc}") from exc

        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("items"), list):
            raise ValueError("Crossref response missing 'message.items' list")

        results: list[ProviderResult] = []
        for item in message["items"][:limit]:
            if not isinstance(item, dict):
                continue
            url = item.get("URL") or (f"https://doi.org/{item['DOI']}" if item.get("DOI") else None)
            if not url or not isinstance(url, str):
                continue
            titles = item.get("title")
            title = (
                str(titles[0])
                if isinstance(titles, list) and titles
                else str(item.get("DOI") or url)
            )
            raw_score = item.get("score")
            results.append(
                ProviderResult(
                    title=title,
                    url=url,
                    snippet=_clean_abstract(item.get("abstract")),
                    published_at=_parse_date_parts(item.get("published")),
                    source_provider=self.name,
                    raw_score=float(raw_score) if isinstance(raw_score, (int, float)) else None,
                    metadata={"doi": item.get("DOI")},
                )
            )
        return results, None

    async def health_check(self) -> bool:
        """Verify Crossref API reachability with a 1-row heartbeat query."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get({"rows": 0})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
