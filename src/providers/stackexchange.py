"""Stack Exchange API v2.3 search provider adapter."""

import html
from datetime import UTC, datetime

import httpx
from pydantic import SecretStr

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider


class StackExchangeProvider(BaseSearchProvider):
    """Discovery adapter for Stack Exchange (Stack Overflow) REST API."""

    name = "stackexchange"
    supported_categories = {SearchCategory.CODE, SearchCategory.GENERAL}

    def __init__(
        self,
        api_url: str = "https://api.stackexchange.com/2.3/search/advanced",
        site: str = "stackoverflow",
        api_key: SecretStr | str | None = None,
        user_agent: str = "LLMSearch/0.1 (self-hosted)",
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_url = api_url
        self.site = site
        if isinstance(api_key, SecretStr):
            self._api_key: str | None = api_key.get_secret_value()
        else:
            raw_key = api_key.strip() if isinstance(api_key, str) else ""
            self._api_key = raw_key or None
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
        params: dict[str, str | int] = {
            "q": query,
            "site": self.site,
            "pagesize": max(1, min(limit, 20)),
            "order": "desc",
            "sort": "relevance",
        }
        if self._api_key:
            params["key"] = self._api_key

        resp = await self._get(params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"Malformed Stack Exchange JSON response: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("Stack Exchange response missing 'items' list")

        quota = None
        if "quota_max" in payload or "quota_remaining" in payload:
            quota = QuotaInfo(
                limit=payload.get("quota_max"),
                remaining=payload.get("quota_remaining"),
            )

        results: list[ProviderResult] = []
        for item in payload["items"][:limit]:
            if not isinstance(item, dict):
                continue
            url = item.get("link")
            if not url or not isinstance(url, str):
                continue

            tags = item.get("tags") if isinstance(item.get("tags"), list) else []
            score = item.get("score")
            is_answered = bool(item.get("is_answered"))
            snippet = (
                f"Tags: {', '.join(str(t) for t in tags)} | "
                f"Score: {score} | Answered: {is_answered}"
            )
            creation_date = item.get("creation_date")
            published_at = (
                datetime.fromtimestamp(int(creation_date), tz=UTC)
                if isinstance(creation_date, (int, float))
                else None
            )

            results.append(
                ProviderResult(
                    title=html.unescape(str(item.get("title") or url)),
                    url=url,
                    snippet=snippet,
                    published_at=published_at,
                    source_provider=self.name,
                    raw_score=float(score) if isinstance(score, (int, float)) else None,
                    metadata={
                        "tags": tags,
                        "is_answered": is_answered,
                        "answer_count": item.get("answer_count"),
                    },
                )
            )
        return results, quota

    async def health_check(self) -> bool:
        """Verify Stack Exchange API reachability."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get({"q": "python", "site": self.site, "pagesize": 1})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
