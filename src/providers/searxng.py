"""SearXNG meta-search provider adapter."""

from datetime import UTC, datetime

import httpx

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider

_CATEGORY_MAP: dict[SearchCategory, str] = {
    SearchCategory.GENERAL: "general",
    SearchCategory.NEWS: "news",
    SearchCategory.CODE: "it",
    SearchCategory.ACADEMIC: "science",
}


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class SearXNGProvider(BaseSearchProvider):
    """Discovery adapter for self-hosted SearXNG JSON API."""

    name = "searxng"
    supported_categories = {
        SearchCategory.GENERAL,
        SearchCategory.NEWS,
        SearchCategory.CODE,
        SearchCategory.ACADEMIC,
    }

    def __init__(
        self,
        base_url: str = "http://searxng:8080",
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.base_url = base_url.rstrip("/")
        self._client = client

    async def _get(self, path: str, params: dict[str, str | int]) -> httpx.Response:
        url = f"{self.base_url}{path}"
        if self._client is not None:
            resp = await self._client.get(url, params=params, timeout=self.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp

    async def _execute_search(
        self,
        query: str,
        category: SearchCategory,
        limit: int,
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        params = {
            "q": query,
            "format": "json",
            "categories": _CATEGORY_MAP.get(category, "general"),
            "pageno": 1,
        }
        resp = await self._get("/search", params=params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"Malformed SearXNG JSON response: {exc}") from exc

        if not isinstance(payload, dict) or "results" not in payload:
            raise ValueError("SearXNG response missing 'results' key")

        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("SearXNG 'results' field must be a list")

        results: list[ProviderResult] = []
        for item in raw_results[:limit]:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not url or not isinstance(url, str):
                continue
            raw_score = item.get("score")
            results.append(
                ProviderResult(
                    title=str(item.get("title") or url),
                    url=url,
                    snippet=str(item.get("content") or ""),
                    published_at=_parse_iso_datetime(item.get("publishedDate")),
                    source_provider=self.name,
                    raw_score=float(raw_score) if isinstance(raw_score, (int, float)) else None,
                    metadata={
                        "engine": item.get("engine"),
                        "engines": item.get("engines", []),
                    },
                )
            )
        return results, None

    async def health_check(self) -> bool:
        """Verify SearXNG responds on its JSON search or health endpoint."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get("/healthz", params={})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
