"""Unit tests for QueryPlanner and ProviderRouter."""

import pytest
from src.core.models import ProviderResult, QuotaInfo, SearchCategory, SearchMode
from src.core.query_planner import QueryPlanner
from src.core.router import ProviderRouter
from src.providers.base import BaseSearchProvider


class _DummyProvider(BaseSearchProvider):
    def __init__(self, name: str, **kwargs) -> None:
        self.name = name
        self.supported_categories = set(SearchCategory)
        super().__init__(**kwargs)

    async def _execute_search(
        self, query: str, category: SearchCategory, limit: int
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        return [], None


def test_query_normalization_and_validation() -> None:
    """QueryPlanner strips control chars, collapses whitespace, and rejects blanks."""
    planner = QueryPlanner()
    assert planner.normalize("  python\t\n  asyncio \x00 lock  ") == "python asyncio lock"

    with pytest.raises(ValueError):
        planner.normalize("   \t\n  ")


def test_quick_mode_planning_and_intent_detection() -> None:
    """Quick mode uses 1 primary query and detects intent deterministically."""
    planner = QueryPlanner()

    code_plan = planner.plan("python asyncio exception", mode=SearchMode.QUICK)
    assert code_plan.detected_category == SearchCategory.CODE
    assert code_plan.queries == ["python asyncio exception"]

    acad_plan = planner.plan("BM25 empirical survey paper", mode=SearchMode.QUICK)
    assert acad_plan.detected_category == SearchCategory.ACADEMIC
    assert acad_plan.queries == ["BM25 empirical survey paper"]

    news_plan = planner.plan("latest release headlines", mode=SearchMode.QUICK)
    assert news_plan.detected_category == SearchCategory.NEWS
    assert news_plan.queries == ["latest release headlines"]


def test_deep_mode_query_expansion() -> None:
    """Deep mode generates 1-3 focused variants while preserving the original query."""
    planner = QueryPlanner()

    deep_code = planner.plan("fastapi middleware", mode=SearchMode.DEEP)
    assert deep_code.detected_category == SearchCategory.CODE
    assert deep_code.queries[0] == "fastapi middleware"
    assert 2 <= len(deep_code.queries) <= 3

    # Long/operator queries avoid unnecessary expansion.
    exact = planner.plan('site:docs.python.org "asyncio.Lock"', mode=SearchMode.DEEP)
    assert exact.queries == ['site:docs.python.org "asyncio.Lock"']


@pytest.mark.asyncio
async def test_provider_router_by_intent_and_unavailability() -> None:
    """Router selects intent-appropriate providers and excludes disabled/open-circuit ones."""
    providers = {
        "searxng": _DummyProvider("searxng"),
        "wikipedia": _DummyProvider("wikipedia", enabled=False),
        "github": _DummyProvider("github", failure_threshold=1, recovery_timeout_s=60.0),
        "stackexchange": _DummyProvider("stackexchange"),
        "crossref": _DummyProvider("crossref"),
        "arxiv": _DummyProvider("arxiv"),
    }
    # Open github's circuit breaker.
    await providers["github"].circuit_breaker.record_failure()

    router = ProviderRouter()

    acad_plan = router.route(SearchCategory.ACADEMIC, providers)
    assert [p.name for p in acad_plan.primary] == ["crossref", "arxiv"]
    assert acad_plan.skipped["wikipedia"] == "disabled"
    assert [p.name for p in acad_plan.fallback] == ["searxng"]

    code_plan = router.route(SearchCategory.CODE, providers)
    assert [p.name for p in code_plan.primary] == ["stackexchange"]
    assert code_plan.skipped["github"] == "circuit_open"
    assert [p.name for p in code_plan.fallback] == ["searxng"]
