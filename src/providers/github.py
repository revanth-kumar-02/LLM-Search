"""GitHub REST API search provider adapter with optional authentication."""

from datetime import UTC, datetime

import httpx
from pydantic import SecretStr

from src.core.models import ProviderResult, QuotaInfo, SearchCategory
from src.providers.base import BaseSearchProvider


def _parse_github_quota(headers: httpx.Headers) -> QuotaInfo | None:
    limit_raw = headers.get("X-RateLimit-Limit")
    rem_raw = headers.get("X-RateLimit-Remaining")
    reset_raw = headers.get("X-RateLimit-Reset")
    if limit_raw is None and rem_raw is None:
        return None
    try:
        limit = int(limit_raw) if limit_raw is not None else None
        remaining = int(rem_raw) if rem_raw is not None else None
        reset_at = (
            datetime.fromtimestamp(int(reset_raw), tz=UTC)
            if reset_raw is not None
            else None
        )
        return QuotaInfo(limit=limit, remaining=remaining, reset_at=reset_at)
    except ValueError:
        return None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class GitHubProvider(BaseSearchProvider):
    """Discovery adapter for GitHub REST Search API."""

    name = "github"
    supported_categories = {SearchCategory.CODE, SearchCategory.GENERAL}

    def __init__(
        self,
        api_base_url: str = "https://api.github.com",
        github_token: SecretStr | str | None = None,
        user_agent: str = "LLMSearch/0.1",
        client: httpx.AsyncClient | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_base_url = api_base_url.rstrip("/")
        if isinstance(github_token, SecretStr):
            self._token: str | None = github_token.get_secret_value()
        else:
            raw = github_token.strip() if isinstance(github_token, str) else ""
            self._token = raw or None
        self.user_agent = user_agent
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": self.user_agent,
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def _get(self, path: str, params: dict[str, str | int]) -> httpx.Response:
        url = f"{self.api_base_url}{path}"
        headers = self._headers()
        if self._client is not None:
            resp = await self._client.get(
                url,
                params=params,
                headers=headers,
                timeout=self.timeout_s,
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(url, params=params, headers=headers)
        resp.raise_for_status()
        return resp

    async def _execute_search(
        self,
        query: str,
        category: SearchCategory,
        limit: int,
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        # GitHub /search/code requires authentication; unauthenticated uses /search/repositories.
        use_code_endpoint = bool(self._token) and category == SearchCategory.CODE
        endpoint = "/search/code" if use_code_endpoint else "/search/repositories"
        params: dict[str, str | int] = {
            "q": query,
            "per_page": max(1, min(limit, 30)),
        }
        if not use_code_endpoint:
            params["sort"] = "stars"
            params["order"] = "desc"

        resp = await self._get(endpoint, params=params)
        quota = _parse_github_quota(resp.headers)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"Malformed GitHub JSON response: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("GitHub response missing 'items' list")

        results: list[ProviderResult] = []
        for item in payload["items"][:limit]:
            if not isinstance(item, dict):
                continue
            url = item.get("html_url")
            if not url or not isinstance(url, str):
                continue

            if use_code_endpoint:
                repo = item.get("repository") or {}
                repo_name = repo.get("full_name", "")
                path = item.get("path", "")
                title = f"{repo_name}: {path}".strip(": ") or str(item.get("name") or url)
                snippet = str(repo.get("description") or "")
                published = None
                meta = {"repository": repo_name, "path": path}
            else:
                title = str(item.get("full_name") or item.get("name") or url)
                snippet = str(item.get("description") or "")
                published = _parse_iso_datetime(item.get("updated_at"))
                meta = {
                    "stars": item.get("stargazers_count"),
                    "language": item.get("language"),
                }

            results.append(
                ProviderResult(
                    title=title,
                    url=url,
                    snippet=snippet,
                    published_at=published,
                    source_provider=self.name,
                    metadata=meta,
                )
            )
        return results, quota

    async def health_check(self) -> bool:
        """Check GitHub rate_limit endpoint reachability."""
        if not await super().health_check():
            return False
        try:
            resp = await self._get("/rate_limit", params={})
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False
