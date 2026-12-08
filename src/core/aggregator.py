"""Parallel provider search execution with bounded concurrency and failover."""

import asyncio
from dataclasses import dataclass, field

from src.core.models import (
    NetworkErrorKind,
    ProviderResult,
    ProviderSearchOutcome,
    SearchCategory,
)
from src.core.router import RoutingPlan
from src.monitoring.logging import get_logger
from src.providers.base import BaseSearchProvider

logger = get_logger(__name__)


@dataclass
class AggregationOutcome:
    """Consolidated outcomes from primary and optional fallback providers."""

    outcomes: list[ProviderSearchOutcome] = field(default_factory=list)
    batches: list[list[ProviderResult]] = field(default_factory=list)
    partial_failure: bool = False
    warnings: list[str] = field(default_factory=list)
    used_fallback: bool = False


class SearchAggregator:
    """Executes provider searches concurrently with bounded semaphore and failover."""

    def __init__(
        self,
        max_concurrent_tasks: int = 5,
        global_timeout_s: float = 8.0,
    ) -> None:
        self.max_concurrent_tasks = max(1, max_concurrent_tasks)
        self.global_timeout_s = max(0.5, global_timeout_s)

    async def _run_batch(
        self,
        providers: list[BaseSearchProvider],
        queries: list[str],
        category: SearchCategory,
        limit_per_provider: int,
        timeout_s: float,
    ) -> list[ProviderSearchOutcome]:
        if not providers or not queries:
            return []

        sem = asyncio.Semaphore(self.max_concurrent_tasks)

        async def _guarded_call(
            provider: BaseSearchProvider,
            query: str,
        ) -> ProviderSearchOutcome:
            async with sem:
                return await provider.search(
                    query=query,
                    category=category,
                    limit=limit_per_provider,
                )

        tasks = [
            asyncio.create_task(_guarded_call(provider, q))
            for provider in providers
            for q in queries
        ]

        try:
            raw_outcomes = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout_s,
            )
        except TimeoutError:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            return [
                ProviderSearchOutcome(
                    provider_name="aggregator",
                    query=queries[0],
                    success=False,
                    error_kind=NetworkErrorKind.READ_TIMEOUT,
                    error_message=f"Global aggregation timeout after {timeout_s}s",
                )
            ]

        outcomes: list[ProviderSearchOutcome] = []
        for idx, item in enumerate(raw_outcomes):
            if isinstance(item, BaseException):
                provider_idx = idx // len(queries)
                query_idx = idx % len(queries)
                outcomes.append(
                    ProviderSearchOutcome(
                        provider_name=providers[provider_idx].name,
                        query=queries[query_idx],
                        success=False,
                        error_kind=NetworkErrorKind.UNKNOWN,
                        error_message=str(item),
                    )
                )
            else:
                outcomes.append(item)
        return outcomes

    async def execute(
        self,
        queries: list[str],
        category: SearchCategory,
        routing_plan: RoutingPlan,
        limit_per_provider: int = 10,
        global_timeout_s: float | None = None,
    ) -> AggregationOutcome:
        """Run primary providers concurrently and fail over to fallbacks if needed."""
        agg = AggregationOutcome()
        timeout_s = global_timeout_s or self.global_timeout_s

        for name, reason in routing_plan.skipped.items():
            if reason == "circuit_open":
                agg.partial_failure = True
                agg.warnings.append(f"{name}: skipped (circuit_open)")

        primary_outcomes = await self._run_batch(
            providers=routing_plan.primary,
            queries=queries,
            category=category,
            limit_per_provider=limit_per_provider,
            timeout_s=timeout_s,
        )
        agg.outcomes.extend(primary_outcomes)

        primary_results_count = 0
        primary_failures = 0
        for outcome in primary_outcomes:
            if outcome.success:
                if outcome.results:
                    agg.batches.append(outcome.results)
                    primary_results_count += len(outcome.results)
            else:
                primary_failures += 1
                agg.partial_failure = True
                kind = outcome.error_kind.value if outcome.error_kind else "unknown"
                agg.warnings.append(
                    f"{outcome.provider_name}: {kind} ({outcome.error_message or 'failed'})"
                )

        # Trigger fallback if no primary providers were available, or all primary calls failed,
        # or primary returned 0 results while at least one primary failed.
        no_primary = len(routing_plan.primary) == 0
        all_primary_failed = bool(primary_outcomes) and primary_failures == len(primary_outcomes)
        empty_with_failure = primary_results_count == 0 and (
            primary_failures > 0 or agg.partial_failure
        )

        if (no_primary or all_primary_failed or empty_with_failure) and routing_plan.fallback:
            agg.used_fallback = True
            logger.info(
                "triggering_fallback_providers",
                category=category.value,
                fallback_providers=[p.name for p in routing_plan.fallback],
            )
            fallback_outcomes = await self._run_batch(
                providers=routing_plan.fallback,
                queries=queries,
                category=category,
                limit_per_provider=limit_per_provider,
                timeout_s=timeout_s,
            )
            agg.outcomes.extend(fallback_outcomes)
            for outcome in fallback_outcomes:
                if outcome.success:
                    if outcome.results:
                        agg.batches.append(outcome.results)
                else:
                    agg.partial_failure = True
                    kind = outcome.error_kind.value if outcome.error_kind else "unknown"
                    agg.warnings.append(
                        f"{outcome.provider_name}: {kind} ({outcome.error_message or 'failed'})"
                    )

        return agg
