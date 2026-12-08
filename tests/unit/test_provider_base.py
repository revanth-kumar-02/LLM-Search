"""Unit tests for BaseSearchProvider retries, timeouts, health registry, and isolation."""

import asyncio

import httpx
import pytest
from src.core.models import (
    CircuitState,
    NetworkErrorKind,
    ProviderResult,
    QuotaInfo,
    SearchCategory,
)
from src.monitoring.health import ProviderHealthRegistry
from src.providers.base import BaseSearchProvider


class _StubProvider(BaseSearchProvider):
    name = "stub"
    supported_categories = {SearchCategory.GENERAL}

    def __init__(self, behavior, **kwargs) -> None:
        super().__init__(**kwargs)
        self._behavior = behavior
        self.calls = 0

    async def _execute_search(
        self,
        query: str,
        category: SearchCategory,
        limit: int,
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        self.calls += 1
        return await self._behavior(self.calls, query)


@pytest.mark.asyncio
async def test_provider_retries_transient_timeout_then_succeeds() -> None:
    """Transient ReadTimeout is retried with backoff and updates health registry."""
    registry = ProviderHealthRegistry()

    async def behavior(call_num: int, query: str):
        if call_num == 1:
            raise httpx.ReadTimeout("timed out")
        return (
            [
                ProviderResult(
                    title="Result",
                    url="https://example.com",
                    snippet="ok",
                    source_provider="stub",
                )
            ],
            QuotaInfo(limit=100, remaining=99),
        )

    provider = _StubProvider(
        behavior=behavior,
        timeout_s=1.0,
        max_retries=2,
        backoff_base_s=0.01,
        health_registry=registry,
    )
    outcome = await provider.search("test")

    assert outcome.success is True
    assert provider.calls == 2
    assert len(outcome.results) == 1
    assert outcome.quota is not None
    assert outcome.quota.remaining == 99

    snap = registry.get_snapshot("stub")
    assert snap.circuit_state == CircuitState.CLOSED
    assert snap.total_requests == 1
    assert snap.total_failures == 0


@pytest.mark.asyncio
async def test_provider_enforces_timeout_and_opens_circuit() -> None:
    """Slow provider hits asyncio.wait_for timeout and trips circuit breaker."""
    registry = ProviderHealthRegistry()

    async def slow_behavior(call_num: int, query: str):
        await asyncio.sleep(0.2)
        return [], None

    provider = _StubProvider(
        behavior=slow_behavior,
        timeout_s=0.03,
        max_retries=0,
        failure_threshold=2,
        recovery_timeout_s=10.0,
        health_registry=registry,
    )

    out1 = await provider.search("q1")
    assert out1.success is False
    assert out1.error_kind == NetworkErrorKind.READ_TIMEOUT

    out2 = await provider.search("q2")
    assert out2.success is False
    assert provider.circuit_breaker.state == CircuitState.OPEN

    # Third call is short-circuited without calling _execute_search.
    calls_before = provider.calls
    out3 = await provider.search("q3")
    assert out3.success is False
    assert out3.error_kind == NetworkErrorKind.CIRCUIT_OPEN
    assert provider.calls == calls_before


@pytest.mark.asyncio
async def test_provider_does_not_retry_non_retryable_401() -> None:
    """HTTP 401 fails immediately without wasting retries."""
    req = httpx.Request("GET", "https://api.example.com/search")
    resp = httpx.Response(401, request=req)

    async def auth_fail(call_num: int, query: str):
        raise httpx.HTTPStatusError("Unauthorized", request=req, response=resp)

    provider = _StubProvider(behavior=auth_fail, max_retries=2, backoff_base_s=0.01)
    outcome = await provider.search("q")

    assert outcome.success is False
    assert outcome.error_kind == NetworkErrorKind.HTTP_STATUS
    assert provider.calls == 1
