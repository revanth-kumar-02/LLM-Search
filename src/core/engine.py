"""Shared SearchEngine orchestrating planning, routing, fetch, chunking, BM25, and cache."""

import asyncio
import math
import time
import uuid

from src.cache.sqlite_cache import SQLiteCache, make_search_cache_key
from src.chunking.chunker import Chunker, DocumentChunk
from src.config.settings import Settings, get_settings
from src.core.aggregator import SearchAggregator
from src.core.deduplicator import canonicalize_url, deduplicate_results, extract_domain
from src.core.models import (
    AggregatedResult,
    ExtractedDocument,
    ExtractionStatus,
    NetworkErrorKind,
    RankedChunk,
    ReadResponse,
    SearchCategory,
    SearchMode,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from src.core.query_planner import QueryPlanner
from src.core.ranker import (
    AggregationRanker,
    BM25ChunkRanker,
    TokenBudgetPacker,
    paginate_results,
)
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
        chunker: Chunker | None = None,
        chunk_ranker: BM25ChunkRanker | None = None,
        packer: TokenBudgetPacker | None = None,
        cache: SQLiteCache | None = None,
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
        self.chunker = chunker or Chunker(
            chars_per_token_estimate=self.settings.chars_per_token_estimate
        )
        self.chunk_ranker = chunk_ranker or BM25ChunkRanker()
        self.packer = packer or TokenBudgetPacker(
            chars_per_token_estimate=self.settings.chars_per_token_estimate,
            token_safety_margin=self.settings.token_safety_margin,
        )
        self.cache = cache

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / self.settings.chars_per_token_estimate)

    async def _fetch_and_extract_one(
        self,
        res: AggregatedResult,
        category: SearchCategory,
    ) -> tuple[AggregatedResult, ExtractedDocument | None]:
        assert self.fetcher is not None
        assert self.extractor is not None

        if self.cache is not None:
            cached_doc = await self.cache.get_document(res.canonical_url)
            if cached_doc is not None:
                return res, cached_doc

        fetch_res = await self.fetcher.fetch(res.url)
        if not fetch_res.success:
            return res, None

        doc = await self.extractor.extract(
            raw_bytes=fetch_res.body,
            url=res.url,
            final_url=fetch_res.final_url,
            content_type=fetch_res.content_type,
            charset=fetch_res.charset,
            source_provider=res.source_provider,
            fallback_title=res.title,
        )
        if (
            self.cache is not None
            and doc.extraction_status == ExtractionStatus.EXTRACTED
            and doc.markdown_content
        ):
            await self.cache.set_document(doc, category=category)

        return res, doc

    def _chunks_for_result(
        self,
        res: AggregatedResult,
        doc: ExtractedDocument | None,
    ) -> tuple[list[DocumentChunk], ExtractionStatus, ExtractedDocument | None]:
        if (
            doc is not None
            and doc.extraction_status == ExtractionStatus.EXTRACTED
            and doc.markdown_content
        ):
            chunks = self.chunker.chunk_document(
                doc, contributing_providers=res.contributing_providers
            )
            if chunks:
                return chunks, ExtractionStatus.EXTRACTED, doc

        if res.snippet:
            fallback_chunk = DocumentChunk(
                chunk_id=f"snippet-{res.canonical_url}",
                index=0,
                content=res.snippet,
                heading_context="",
                url=res.url,
                canonical_url=res.canonical_url,
                title=res.title,
                source_provider=res.source_provider,
                contributing_providers=res.contributing_providers,
                published_at=res.published_at,
                char_count=len(res.snippet),
                token_estimate=self._estimate_tokens(res.snippet),
            )
            return [fallback_chunk], ExtractionStatus.SNIPPET_FALLBACK, doc

        return [], ExtractionStatus.SNIPPET_FALLBACK, doc

    async def search(
        self,
        request: SearchRequest,
        request_id: str | None = None,
        infer_category: bool = True,
    ) -> SearchResponse:
        """Execute end-to-end discovery, extraction, chunking, BM25 ranking, and packing."""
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

        max_tokens = request.max_tokens or self.settings.default_max_tokens
        max_chars = request.max_chars or self.settings.default_max_chars
        cache_key = make_search_cache_key(
            normalized_query=planned.normalized_query,
            mode=request.mode.value,
            category=planned.detected_category.value,
            page=request.page,
            page_size=request.page_size,
            max_tokens=max_tokens,
            max_chars=max_chars,
        )
        if self.cache is not None:
            cached_resp = await self.cache.get_search(cache_key)
            if cached_resp is not None:
                return cached_resp.model_copy(
                    update={
                        "request_id": req_id,
                        "timings_ms": {
                            "cache_hit": 1.0,
                            "total": round((time.perf_counter() - t_start) * 1000, 2),
                        },
                    }
                )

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

        # 4. Deduplication, Global Aggregation Ranking & Pagination
        t_rank_start = time.perf_counter()
        deduplicated = deduplicate_results(agg_outcome.batches)
        ranked = self.ranker.score_and_rank(planned.normalized_query, deduplicated)
        paged = paginate_results(ranked, page=request.page, page_size=request.page_size)
        rank_ms = round((time.perf_counter() - t_rank_start) * 1000, 2)

        # 5. Fetch & Extract (bounded by quick/deep max fetches)
        t_fetch_start = time.perf_counter()
        fetched_pairs: list[tuple[AggregatedResult, ExtractedDocument | None]] = []
        if self.fetcher is not None and self.extractor is not None and paged:
            max_fetches = (
                self.settings.quick_max_fetches
                if request.mode == SearchMode.QUICK
                else self.settings.deep_max_fetches
            )
            to_fetch = paged[:max_fetches]
            remainder = paged[max_fetches:]
            fetched_pairs = list(
                await asyncio.gather(
                    *(self._fetch_and_extract_one(r, planned.detected_category) for r in to_fetch)
                )
            )
            fetched_pairs.extend((r, None) for r in remainder)
        else:
            fetched_pairs = [(r, None) for r in paged]
        fetch_extract_ms = round((time.perf_counter() - t_fetch_start) * 1000, 2)

        # 6. Chunking, Code-Aware BM25 Ranking & Token-Budget Packing
        t_pack_start = time.perf_counter()
        all_chunks: list[DocumentChunk] = []
        for res, doc in fetched_pairs:
            doc_chunks, _, _ = self._chunks_for_result(res, doc)
            all_chunks.extend(doc_chunks)

        ranked_chunks = self.chunk_ranker.rank(planned.normalized_query, all_chunks)
        packed = self.packer.pack(
            ranked_chunks,
            max_tokens=max_tokens,
            max_chars=max_chars,
        )

        # Group packed chunks back into SearchResultItems preserving ranked order.
        grouped_chunks: dict[str, list[RankedChunk]] = {}
        for chunk, score in packed.selected:
            grouped_chunks.setdefault(chunk.canonical_url, []).append(
                RankedChunk(
                    chunk_id=chunk.chunk_id,
                    index=chunk.index,
                    content=chunk.content,
                    heading_context=chunk.heading_context,
                    token_estimate=chunk.token_estimate,
                    char_count=chunk.char_count,
                    score=score,
                )
            )

        items: list[SearchResultItem] = []
        for res, doc in fetched_pairs:
            doc_canon = doc.canonical_url if doc and doc.canonical_url else res.canonical_url
            selected_chunks = (
                grouped_chunks.get(doc_canon) or grouped_chunks.get(res.canonical_url) or []
            )
            if not selected_chunks and packed.selected:
                continue
            status = (
                ExtractionStatus.EXTRACTED
                if doc is not None
                and doc.extraction_status == ExtractionStatus.EXTRACTED
                and doc.markdown_content
                else ExtractionStatus.SNIPPET_FALLBACK
            )
            items.append(
                SearchResultItem(
                    title=(doc.title if doc and doc.title else res.title),
                    url=res.url,
                    canonical_url=(doc.canonical_url if doc else res.canonical_url),
                    domain=(doc.domain if doc else res.domain),
                    source_provider=res.source_provider,
                    contributing_providers=res.contributing_providers,
                    author=(doc.author if doc else None),
                    published_at=(
                        doc.published_at if doc and doc.published_at else res.published_at
                    ),
                    relevance_score=res.relevance_score,
                    extraction_status=status,
                    untrusted_content=True,
                    chunks=selected_chunks,
                )
            )
        pack_ms = round((time.perf_counter() - t_pack_start) * 1000, 2)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        response = SearchResponse(
            request_id=req_id,
            query=request.query,
            planned_queries=planned.queries,
            mode=request.mode,
            category=planned.detected_category,
            total_results=len(ranked),
            page=request.page,
            page_size=request.page_size,
            token_estimate=packed.total_tokens_estimate,
            char_count=packed.total_chars,
            truncated=packed.truncated,
            partial_failure=agg_outcome.partial_failure,
            provider_warnings=agg_outcome.warnings,
            results=items,
            timings_ms={
                "plan": plan_ms,
                "discover": discover_ms,
                "rank": rank_ms,
                "fetch_extract": fetch_extract_ms,
                "chunk_pack": pack_ms,
                "total": total_ms,
            },
        )

        if self.cache is not None and not agg_outcome.partial_failure:
            await self.cache.set_search(
                cache_key=cache_key,
                response=response,
                category=planned.detected_category,
            )

        logger.info(
            "search_completed",
            request_id=req_id,
            mode=request.mode.value,
            category=planned.detected_category.value,
            total_results=len(ranked),
            returned=len(items),
            token_estimate=packed.total_tokens_estimate,
            truncated=packed.truncated,
            partial_failure=agg_outcome.partial_failure,
            total_ms=total_ms,
        )
        return response

    async def read_url(
        self,
        url: str,
        max_tokens: int | None = None,
        max_chars: int | None = None,
        request_id: str | None = None,
    ) -> ReadResponse:
        """Fetch, extract, chunk, and pack a single URL using SafeFetcher + ContentExtractor."""
        req_id = request_id or str(uuid.uuid4())
        t_start = time.perf_counter()

        if self.fetcher is None or self.extractor is None:
            raise RuntimeError("SafeFetcher and ContentExtractor must be configured for read_url")

        eff_max_tokens = max_tokens or self.settings.default_max_tokens
        eff_max_chars = max_chars or self.settings.default_max_chars
        canon = canonicalize_url(url)

        if self.cache is not None:
            cached_doc = await self.cache.get_document(canon)
            if cached_doc is not None:
                chunks = self.chunker.chunk_document(cached_doc)
                scored = [(c, 1.0) for c in chunks]
                packed = self.packer.pack(
                    scored, max_tokens=eff_max_tokens, max_chars=eff_max_chars
                )
                return ReadResponse(
                    request_id=req_id,
                    url=url,
                    final_url=cached_doc.final_url,
                    canonical_url=cached_doc.canonical_url,
                    domain=cached_doc.domain,
                    title=cached_doc.title,
                    author=cached_doc.author,
                    published_at=cached_doc.published_at,
                    description=cached_doc.description,
                    language=cached_doc.language,
                    extraction_status=cached_doc.extraction_status,
                    untrusted_content=True,
                    token_estimate=packed.total_tokens_estimate,
                    char_count=packed.total_chars,
                    truncated=packed.truncated,
                    warnings=cached_doc.warnings,
                    chunks=[
                        RankedChunk(
                            chunk_id=c.chunk_id,
                            index=c.index,
                            content=c.content,
                            heading_context=c.heading_context,
                            token_estimate=c.token_estimate,
                            char_count=c.char_count,
                            score=score,
                        )
                        for c, score in packed.selected
                    ],
                    timings_ms={
                        "cache_hit": 1.0,
                        "total": round((time.perf_counter() - t_start) * 1000, 2),
                    },
                )

        fetch_res = await self.fetcher.fetch(url)
        if not fetch_res.success:
            if fetch_res.error_kind == NetworkErrorKind.SSRF_BLOCKED:
                from src.fetcher.ssrf import SSRFError

                raise SSRFError(fetch_res.error_message or "Blocked destination address or scheme")
            return ReadResponse(
                request_id=req_id,
                url=url,
                final_url=fetch_res.final_url,
                canonical_url=canon,
                domain=extract_domain(url),
                extraction_status=ExtractionStatus.FAILED,
                untrusted_content=True,
                token_estimate=0,
                char_count=0,
                truncated=False,
                warnings=[fetch_res.error_message or "Fetch failed"],
                chunks=[],
                timings_ms={"total": round((time.perf_counter() - t_start) * 1000, 2)},
            )

        doc = await self.extractor.extract(
            raw_bytes=fetch_res.body,
            url=url,
            final_url=fetch_res.final_url,
            content_type=fetch_res.content_type,
            charset=fetch_res.charset,
            source_provider="direct_read",
        )
        if (
            self.cache is not None
            and doc.extraction_status == ExtractionStatus.EXTRACTED
            and doc.markdown_content
        ):
            await self.cache.set_document(doc, category=SearchCategory.GENERAL)

        chunks = self.chunker.chunk_document(doc)
        packed = self.packer.pack(
            [(c, 1.0) for c in chunks],
            max_tokens=eff_max_tokens,
            max_chars=eff_max_chars,
        )
        return ReadResponse(
            request_id=req_id,
            url=url,
            final_url=doc.final_url,
            canonical_url=doc.canonical_url,
            domain=doc.domain,
            title=doc.title,
            author=doc.author,
            published_at=doc.published_at,
            description=doc.description,
            language=doc.language,
            extraction_status=doc.extraction_status,
            untrusted_content=True,
            token_estimate=packed.total_tokens_estimate,
            char_count=packed.total_chars,
            truncated=packed.truncated,
            warnings=doc.warnings,
            chunks=[
                RankedChunk(
                    chunk_id=c.chunk_id,
                    index=c.index,
                    content=c.content,
                    heading_context=c.heading_context,
                    token_estimate=c.token_estimate,
                    char_count=c.char_count,
                    score=score,
                )
                for c, score in packed.selected
            ],
            timings_ms={"total": round((time.perf_counter() - t_start) * 1000, 2)},
        )
