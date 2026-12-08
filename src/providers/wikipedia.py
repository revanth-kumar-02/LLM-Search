"""Wikipedia MediaWiki Action API search provider adapter."""

import html
import re
from datetime import UTC, datetime
from urllib.parse import quote

import httpx

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_snippet(raw: str) -> str:
    return html.unescape(_HTML_TAG_RE.sub("", raw)).strip()


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class WikipediaProvider(BaseSearchProvider):
    """Discovery adapter for Wikipedia's free MediaWiki Action API."""

    name = "wikipedia"
    supported_categories = {SearchCategory.GENERAL, SearchCategory.ACADEMIC}

    def __init__(
        self,
        api_url: str = "https://en.wikipedia.org/w/api.php",
        user_agent: str = (
            "LLMSearch/0.1 (https://localhost/llm-search; mailto:admin@localhost.local)"
        ),
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_url = api_url
        self.user_agent = user_agent
        self._client = client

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
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max(1, min(limit, 20)),
            "format": "json",
            "utf8": 1,
        }
        resp = await self._get(params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"Malformed Wikipedia JSON response: {exc}") from exc

        query_obj = payload.get("query") if isinstance(payload, dict) else None
        if not isinstance(query_obj, dict) or not isinstance(query_obj.get("search"), list):
            raise ValueError("Wikipedia response missing 'query.search' list")

        results: list[ProviderResult] = []
        for item in query_obj["search"][:limit]:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            if not title or not isinstance(title, str):
                continue
            slug = quote(title.replace(" ", "_"), safe="/:_")
            results.append(
                ProviderResult(
                    title=title,
                    url=f"https://en.wikipedia.org/wiki/{slug}",
                    snippet=_clean_snippet(str(item.get("snippet") or "")),
                    published_at=_parse_timestamp(item.get("timestamp")),
                    source_provider=self.name,
                    metadata={"pageid": item.get("pageid")},
                )
            )
        return results, None

    async def health_check(self) -> bool:
        """Verify Wikipedia API reachability with a minimal siteinfo query."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get({"action": "query", "meta": "siteinfo", "format": "json"})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
