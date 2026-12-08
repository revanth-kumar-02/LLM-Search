"""Unit tests for the repeatable Search Quality Evaluation framework."""

import asyncio
import socket
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.config.settings import Settings
from src.core.engine import SearchEngine
from src.core.models import ProviderResult, QuotaInfo, SearchCategory, SearchMode
from src.eval.dataset import DEFAULT_EVAL_DATASET
from src.eval.runner import evaluate_engine
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
from src.providers.base import BaseSearchProvider

_CORPUS: dict[str, list[ProviderResult]] = {
    "gen-1": [
        ProviderResult(
            title="Async HTTPX",
            url="https://www.python-httpx.org/async/",
            snippet="HTTPX async connection pooling.",
            source_provider="searxng",
        )
    ],
    "news-1": [
        ProviderResult(
            title="Python 3.12 Release",
            url="https://www.python.org/downloads/",
            snippet="Python 3.12 security release.",
            source_provider="searxng",
        )
    ],
    "tech-1": [
        ProviderResult(
            title="FastAPI Events",
            url="https://fastapi.tiangolo.com/advanced/events/",
            snippet="FastAPI lifespan events.",
            source_provider="github",
        )
    ],
    "gh-1": [
        ProviderResult(
            title="encode/httpx",
            url="https://github.com/encode/httpx",
            snippet="Async HTTP client for Python.",
            source_provider="github",
        )
    ],
    "acad-1": [
        ProviderResult(
            title="BM25 Study",
            url="https://arxiv.org/abs/0906.0001",
            snippet="BM25 okapi retrieval paper.",
            source_provider="arxiv",
        )
    ],
    "wiki-1": [
        ProviderResult(
            title="Okapi BM25",
            url="https://en.wikipedia.org/wiki/Okapi_BM25",
            snippet="Okapi BM25 ranking function.",
            source_provider="wikipedia",
        )
    ],
    "id-1": [
        ProviderResult(
            title="SafeFetcher Docs",
            url="https://docs.example.com/safefetcher",
            snippet="SafeFetcher._resolve_and_pin implementation.",
            source_provider="searxng",
        )
    ],
    "multi-1": [
        ProviderResult(
            title="SQLite WAL",
            url="https://www.sqlite.org/wal.html",
            snippet="SQLite WAL mode concurrency and checkpointing.",
            source_provider="searxng",
        )
    ],
}


class _CorpusProvider(BaseSearchProvider):
    def __init__(self, name: str, categories: set[SearchCategory], **kwargs) -> None:
        self.name = name
        self.supported_categories = categories
        super().__init__(**kwargs)

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        hits: list[ProviderResult] = []
        q_low = query.lower()
        for case in DEFAULT_EVAL_DATASET:
            if any(w in q_low for w in case.query.lower().split()[:2]):
                hits.extend(_CORPUS.get(case.case_id, []))
        return hits[:limit], None


@pytest.mark.asyncio
async def test_eval_runner_computes_quick_and_deep_reports() -> None:
    """Evaluation runner produces Precision@5, Recall@10, MRR, and validity for quick & deep."""
    providers = {
        "searxng": _CorpusProvider("searxng", set(SearchCategory)),
        "wikipedia": _CorpusProvider(
            "wikipedia", {SearchCategory.GENERAL, SearchCategory.ACADEMIC}
        ),
        "github": _CorpusProvider("github", {SearchCategory.CODE, SearchCategory.GENERAL}),
        "stackexchange": _CorpusProvider("stackexchange", {SearchCategory.CODE}),
        "crossref": _CorpusProvider("crossref", {SearchCategory.ACADEMIC}),
        "arxiv": _CorpusProvider("arxiv", {SearchCategory.ACADEMIC}),
    }

    def html_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=(
                "<html><head><title>Doc</title></head><body><main><p>"
                "Detailed technical content covering HTTPX, FastAPI, BM25, and SQLite WAL."
                "</p></main></body></html>"
            ),
        )

    fetcher = SafeFetcher(transport=httpx.MockTransport(html_handler))
    extractor = ContentExtractor(max_workers=2)
    engine = SearchEngine(
        providers=providers,
        settings=Settings(_env_file=None),
        fetcher=fetcher,
        extractor=extractor,
    )
    addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    loop = asyncio.get_running_loop()

    try:
        with patch.object(loop, "getaddrinfo", new=AsyncMock(return_value=addr)):
            reports = await evaluate_engine(engine, modes=(SearchMode.QUICK, SearchMode.DEEP))

        assert set(reports.keys()) == {"quick", "deep"}
        for mode_name, rep in reports.items():
            assert rep.total_queries == len(DEFAULT_EVAL_DATASET), mode_name
            assert rep.mrr > 0.5
            assert rep.citation_url_validity_rate == 1.0
            assert rep.extraction_success_rate > 0.0
    finally:
        await fetcher.close()
        extractor.shutdown()
