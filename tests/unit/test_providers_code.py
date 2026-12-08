"""Mocked unit tests for GitHub and Stack Exchange provider adapters."""

import httpx
import pytest
import respx
from src.core.models import NetworkErrorKind, SearchCategory
from src.monitoring.health import ProviderHealthRegistry
from src.providers.github import GitHubProvider
from src.providers.stackexchange import StackExchangeProvider


@pytest.mark.asyncio
async def test_github_unauthenticated_uses_repos_and_tracks_quota() -> None:
    """Without token, GitHub queries /search/repositories and parses rate-limit headers."""
    registry = ProviderHealthRegistry()
    with respx.mock:
        route = respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(
                200,
                headers={
                    "X-RateLimit-Limit": "60",
                    "X-RateLimit-Remaining": "59",
                    "X-RateLimit-Reset": "1765200000",
                },
                json={
                    "items": [
                        {
                            "full_name": "encode/httpx",
                            "html_url": "https://github.com/encode/httpx",
                            "description": "Next generation HTTP client",
                            "updated_at": "2026-10-01T10:00:00Z",
                            "stargazers_count": 14000,
                            "language": "Python",
                        }
                    ]
                },
            )
        )
        gh = GitHubProvider(health_registry=registry)
        out = await gh.search("httpx", category=SearchCategory.CODE)

    assert route.called
    assert "Authorization" not in route.calls[0].request.headers
    assert out.success is True
    assert out.results[0].title == "encode/httpx"
    assert out.quota is not None
    assert out.quota.limit == 60
    assert out.quota.remaining == 59
    assert registry.get_snapshot("github").quota.remaining == 59


@pytest.mark.asyncio
async def test_github_authenticated_uses_code_endpoint() -> None:
    """With GITHUB_TOKEN, GitHub CODE search uses /search/code with Bearer header."""
    with respx.mock:
        route = respx.get("https://api.github.com/search/code").mock(
            return_value=httpx.Response(
                200,
                headers={"X-RateLimit-Limit": "5000", "X-RateLimit-Remaining": "4999"},
                json={
                    "items": [
                        {
                            "name": "client.py",
                            "path": "httpx/_client.py",
                            "html_url": "https://github.com/encode/httpx/blob/master/httpx/_client.py",
                            "repository": {
                                "full_name": "encode/httpx",
                                "description": "HTTPX repo",
                            },
                        }
                    ]
                },
            )
        )
        gh = GitHubProvider(github_token="ghp_testtoken")
        out = await gh.search("AsyncClient", category=SearchCategory.CODE)

    assert route.called
    assert route.calls[0].request.headers["Authorization"] == "Bearer ghp_testtoken"
    assert out.success is True
    assert "httpx/_client.py" in out.results[0].title


@pytest.mark.asyncio
async def test_stackexchange_valid_quota_and_malformed() -> None:
    """Stack Exchange unescapes titles, records quota, and isolates malformed JSON."""
    registry = ProviderHealthRegistry()
    with respx.mock:
        route = respx.get("https://api.stackexchange.com/2.3/search/advanced").mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "title": "How to use &quot;asyncio.Lock&quot;?",
                            "link": "https://stackoverflow.com/questions/1",
                            "tags": ["python", "asyncio"],
                            "score": 42,
                            "creation_date": 1765000000,
                            "is_answered": True,
                            "answer_count": 3,
                        }
                    ],
                    "quota_max": 10000,
                    "quota_remaining": 9995,
                },
            )
        )
        se = StackExchangeProvider(api_key="se_key_123", health_registry=registry)
        out = await se.search("asyncio lock", category=SearchCategory.CODE)

    assert route.called
    assert "key=se_key_123" in str(route.calls[0].request.url)
    assert out.success is True
    assert out.results[0].title == 'How to use "asyncio.Lock"?'
    assert out.quota is not None
    assert out.quota.limit == 10000
    assert out.quota.remaining == 9995

    with respx.mock:
        respx.get("https://api.stackexchange.com/2.3/search/advanced").mock(
            return_value=httpx.Response(200, json={"unexpected": True})
        )
        bad = await se.search("broken")
    assert bad.success is False
    assert bad.error_kind == NetworkErrorKind.PARSE_ERROR
