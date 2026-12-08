"""Live upstream smoke tests (run explicitly with `pytest -m live`)."""

import pytest
from src.core.models import SearchCategory
from src.monitoring.diagnostics import NetworkDiagnostics
from src.providers.arxiv import ArxivProvider
from src.providers.crossref import CrossrefProvider
from src.providers.github import GitHubProvider
from src.providers.stackexchange import StackExchangeProvider
from src.providers.wikipedia import WikipediaProvider


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_wikipedia_smoke() -> None:
    """Verify live Wikipedia API returns normalized results."""
    wiki = WikipediaProvider(timeout_s=6.0, max_retries=1)
    out = await wiki.search("FastAPI", limit=2)
    assert out.success is True, f"Wikipedia failed: {out.error_kind} - {out.error_message}"
    assert len(out.results) >= 1


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_github_smoke() -> None:
    """Verify live GitHub unauthenticated repo search and quota headers."""
    gh = GitHubProvider(timeout_s=6.0, max_retries=1)
    out = await gh.search("fastapi", category=SearchCategory.CODE, limit=2)
    assert out.success is True, f"GitHub failed: {out.error_kind} - {out.error_message}"
    assert len(out.results) >= 1
    assert out.quota is not None


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_crossref_smoke() -> None:
    """Verify live Crossref Works API."""
    cr = CrossrefProvider(timeout_s=8.0, max_retries=1)
    out = await cr.search("BM25 retrieval", category=SearchCategory.ACADEMIC, limit=2)
    assert out.success is True, f"Crossref failed: {out.error_kind} - {out.error_message}"
    assert len(out.results) >= 1


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_arxiv_smoke() -> None:
    """Verify live arXiv Atom XML API."""
    arxiv = ArxivProvider(timeout_s=8.0, max_retries=1, min_interval_s=0.0)
    out = await arxiv.search(
        "retrieval augmented generation",
        category=SearchCategory.ACADEMIC,
        limit=2,
    )
    assert out.success is True, f"arXiv failed: {out.error_kind} - {out.error_message}"
    assert len(out.results) >= 1


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_stackexchange_smoke() -> None:
    """Verify live Stack Exchange API."""
    se = StackExchangeProvider(timeout_s=6.0, max_retries=1)
    out = await se.search("python asyncio", category=SearchCategory.CODE, limit=2)
    assert out.success is True, f"StackExchange failed: {out.error_kind} - {out.error_message}"
    assert len(out.results) >= 1
    assert out.quota is not None


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_network_diagnostics_smoke() -> None:
    """Verify live DNS, IPv4, TLS, and HTTP diagnostics against Wikipedia."""
    diag = NetworkDiagnostics(timeout_s=5.0)
    report = await diag.diagnose_target("https://en.wikipedia.org/w/api.php")
    assert report.dns_ok is True
    assert report.ipv4_ok is True
    assert report.tls_ok is True
    assert report.http_ok is True
