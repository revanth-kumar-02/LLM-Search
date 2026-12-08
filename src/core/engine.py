"""Shared SearchEngine orchestrating planning, routing, aggregation, dedup, and ranking."""

import math
import time
import uuid

from src.config.settings import Settings, get_settings
from src.core.aggregator import SearchAggregator
from src.core.deduplicator import deduplicate_results
from src.core.models import (
    ExtractionStatus,
    RankedChunk,
    SearchMode,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from src.core.query_planner import QueryPlanner
from src.core.ranker import AggregationRanker, paginate_results
from src.core.router import ProviderRouter
from src.monitoring.logging import get_logger
from src.providers.base import BaseSearchProvider

logger = get_logger(__name__)


class SearchEngine:
    """Core search orchestration shared by REST API and MCP tools."""

    def __init__(
        self,
        providers: dict[str, BaseSearchProvider],
        settings: Settings | None = None,
        query_planner: QueryPlanner | None = None,
        router: ProviderRouter | None = None,
        aggregator: SearchAggregator | None = None,
        ranker: AggregationRanker | None = None,
    ) -> None:
        self.providers = providers
        self.settings = settings or get_settings()
        self.query_planner = query_planner or QueryPlanner()
        self.router = router or ProviderRouter()
        self.aggregator = aggregator or SearchAggregator(
            max_concurrent_tasks=self.settings.global_max_fetches,
            global_timeout_s=self.settings.provider_timeout_s * 2.0,
        )
        self.ranker = ranker or AggregationRanker()

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / self.settings.chars_per_token_estimate)

    async def search(
        self,
        request: SearchRequest,
        request_id: str | None = None,
        infer_category: bool = True,
    ) -> SearchResponse:
        """Execute end-to-end discovery, deduplication, global ranking, and pagination."""
        req_id = request_id or str(uuid.uuid4())
        t_start = time.perf_counter()

        # 1. Query Planning
        t_plan_start = time.perf_counter()
        planned = self.query_planner.plan(
            query=request.query,
            mode=request.mode,
            category=request.category,
            infer_category=infer_category,
        )
        plan_ms = round((time.perf_counter() - t_plan_start) * 1000, 2)

        # 2. Provider Routing
        routing_plan = self.router.route(planned.detected_category, self.providers)

        # 3. Parallel Search & Failover
        t_discover_start = time.perf_counter()
        global_timeout = (
            self.settings.provider_timeout_s + 1.5
            if request.mode == SearchMode.QUICK
            else self.settings.provider_timeout_s * 3.0
        )
        limit_per_provider = (
            self.settings.quick_max_fetches
            if request.mode == SearchMode.QUICK
            else self.settings.deep_max_fetches
        )
        agg_outcome = await self.aggregator.execute(
            queries=planned.queries,
            category=planned.detected_category,
            routing_plan=routing_plan,
            limit_per_provider=limit_per_provider,
            global_timeout_s=global_timeout,
        )
        discover_ms = round((time.perf_counter() - t_discover_start) * 1000, 2)

        # 4. Deduplication, Global Ranking & Post-Ranking Pagination
        t_rank_start = time.perf_counter()
        deduplicated = deduplicate_results(agg_outcome.batches)
        ranked = self.ranker.score_and_rank(planned.normalized_query, deduplicated)
        paged = paginate_results(ranked, page=request.page, page_size=request.page_size)
        rank_ms = round((time.perf_counter() - t_rank_start) * 1000, 2)

        # 5. Build SearchResultItems (snippet-level in Phase 3; Phase 4 adds full extraction)
        items: list[SearchResultItem] = []
        total_tokens = 0
        total_chars = 0
        for res in paged:
            chunks: list[RankedChunk] = []
            if res.snippet:
                tok = self._estimate_tokens(res.snippet)
                ch = len(res.snippet)
                chunks.append(
                    RankedChunk(
                        index=0,
                        content=res.snippet,
                        token_estimate=tok,
                        char_count=ch,
                        score=res.relevance_score,
                    )
                )
                total_tokens += tok
                total_chars += ch

            items.append(
                SearchResultItem(
                    title=res.title,
                    url=res.url,
                    canonical_url=res.canonical_url,
                    domain=res.domain,
                    source_provider=res.source_provider,
                    contributing_providers=res.contributing_providers,
                    published_at=res.published_at,
                    relevance_score=res.relevance_score,
                    extraction_status=ExtractionStatus.SNIPPET_FALLBACK,
                    untrusted_content=True,
                    chunks=chunks,
                )
            )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        logger.info(
            "search_completed",
            request_id=req_id,
            mode=request.mode.value,
            category=planned.detected_category.value,
            total_results=len(ranked),
            returned=len(items),
            partial_failure=agg_outcome.partial_failure,
            total_ms=total_ms,
        )

        return SearchResponse(
            request_id=req_id,
            query=request.query,
            planned_queries=planned.queries,
            mode=request.mode,
            category=planned.detected_category,
            total_results=len(ranked),
            page=request.page,
            page_size=request.page_size,
            token_estimate=total_tokens,
            char_count=total_chars,
            truncated=False,
            partial_failure=agg_outcome.partial_failure,
            provider_warnings=agg_outcome.warnings,
            results=items,
            timings_ms={
                "plan": plan_ms,
                "discover": discover_ms,
                "rank": rank_ms,
                "total": total_ms,
            },
        )
