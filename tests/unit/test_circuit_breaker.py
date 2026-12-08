"""Unit tests for CircuitBreaker state transitions and HALF_OPEN concurrency."""

import asyncio

import pytest
from src.core.models import CircuitState
from src.providers.base import CircuitBreaker


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_recovers() -> None:
    """Circuit opens after threshold failures, allows 1 probe after cooldown, then closes."""
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=0.05)
    assert cb.state == CircuitState.CLOSED
    assert await cb.allow_request() is True

    await cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.allow_request() is False

    await asyncio.sleep(0.06)
    assert await cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN

    await cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.consecutive_failures == 0


@pytest.mark.asyncio
async def test_circuit_breaker_failed_probe_reopens() -> None:
    """A failed HALF_OPEN probe immediately transitions back to OPEN."""
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0.03)
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    await asyncio.sleep(0.04)
    assert await cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN

    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.allow_request() is False


@pytest.mark.asyncio
async def test_half_open_permits_only_single_concurrent_probe() -> None:
    """Concurrent callers after recovery timeout admit exactly 1 probe and fast-fail others."""
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0.03)
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN

    await asyncio.sleep(0.04)

    # Fire 20 concurrent allow_request calls simultaneously.
    admissions = await asyncio.gather(*(cb.allow_request() for _ in range(20)))
    assert admissions.count(True) == 1
    assert admissions.count(False) == 19
    assert cb.state == CircuitState.HALF_OPEN

    # While probe is still in flight, another caller is also rejected.
    assert await cb.allow_request() is False

    # Once probe succeeds, normal traffic resumes.
    await cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert await cb.allow_request() is True
