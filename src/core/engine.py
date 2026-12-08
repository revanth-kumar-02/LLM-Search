"""Shared SearchEngine orchestrating planning, routing, aggregation, fetch, and extraction."""

import asyncio
import math
import time
import uuid

from src.config.settings import Settings, get_settings
from src.core.aggregator import SearchAggregator
from src.core.deduplicator import deduplicate_results
from src.core.models import (
    AggregatedResult,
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
from src.extractors.content_extractor import ContentExtractor
from src.fetcher.safe_fetcher import SafeFetcher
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
        fetcher: SafeFetcher | None = None,
        extractor: ContentExtractor | None = None,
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
        self.fetcher = fetcher
        self.extractor = extractor or (
            ContentExtractor(max_workers=self.settings.extraction_workers)
            if fetcher is not None
            else None
        )

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / self.settings.chars_per_token_estimate)

    async def _fetch_and_extract_one(self, res: AggregatedResult) -> SearchResultItem:
        assert self.fetcher is not None
        assert self.extractor is not None

        fetch_res = await self.fetcher.fetch(res.url)
        if not fetch_res.success:
            return self._snippet_fallback_item(res)

        doc = await self.extractor.extract(
            raw_bytes=fetch_res.body,
            url=res.url,
            final_url=fetch_res.final_url,
            content_type=fetch_res.content_type,
            charset=fetch_res.charset,
            source_provider=res.source_provider,
            fallback_title=res.title,
        )
        content = (
            doc.markdown_content
            if doc.extraction_status == ExtractionStatus.EXTRACTED and doc.markdown_content
            else res.snippet
        )
        status = (
            ExtractionStatus.EXTRACTED
            if doc.extraction_status == ExtractionStatus.EXTRACTED and doc.markdown_content
            else ExtractionStatus.SNIPPET_FALLBACK
        )
        chunks: list[RankedChunk] = []
        if content:
            chunks.append(
                RankedChunk(
                    index=0,
                    content=content,
                    token_estimate=self._estimate_tokens(content),
                    char_count=len(content),
                    score=res.relevance_score,
                )
            )
        return SearchResultItem(
            title=doc.title or res.title,
            url=res.url,
            canonical_url=doc.canonical_url or res.canonical_url,
            domain=doc.domain or res.domain,
            source_provider=res.source_provider,
            contributing_providers=res.contributing_providers,
            author=doc.author,
            published_at=doc.published_at or res.published_at,
            relevance_score=res.relevance_score,
            extraction_status=status,
            untrusted_content=True,
            chunks=chunks,
        )

    def _snippet_fallback_item(self, res: AggregatedResult) -> SearchResultItem:
        chunks: list[RankedChunk] = []
        if res.snippet:
            chunks.append(
                RankedChunk(
                    index=0,
                    content=res.snippet,
                    token_estimate=self._estimate_tokens(res.snippet),
                    char_count=len(res.snippet),
                    score=res.relevance_score,
                )
            )
        return SearchResultItem(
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

        # 5. Fetch & Extract (when SafeFetcher is configured), else snippet fallback
        t_fetch_start = time.perf_counter()
        if self.fetcher is not None and self.extractor is not None and paged:
            max_fetches = (
                self.settings.quick_max_fetches
                if request.mode == SearchMode.QUICK
                else self.settings.deep_max_fetches
            )
            to_fetch = paged[:max_fetches]
            remainder = paged[max_fetches:]
            fetched_items = list(
                await asyncio.gather(*(self._fetch_and_extract_one(r) for r in to_fetch))
            )
            items = fetched_items + [self._snippet_fallback_item(r) for r in remainder]
        else:
            items = [self._snippet_fallback_item(res) for res in paged]
        fetch_extract_ms = round((time.perf_counter() - t_fetch_start) * 1000, 2)

        total_tokens = sum(c.token_estimate for item in items for c in item.chunks)
        total_chars = sum(c.char_count for item in items for c in item.chunks)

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
                "fetch_extract": fetch_extract_ms,
                "total": total_ms,
            },
        )
