"""Common search provider abstraction, retry/backoff, and concurrency-safe circuit breaker."""

import asyncio
import random
import socket
import ssl
import time
from abc import ABC, abstractmethod

import httpx

from src.core.models import (
    CircuitState,
    NetworkErrorKind,
    ProviderResult,
    ProviderSearchOutcome,
    QuotaInfo,
    SearchCategory,
)
from src.monitoring.health import ProviderHealthRegistry
from src.monitoring.logging import get_logger

logger = get_logger(__name__)


class CircuitBreaker:
    """Async-safe 3-state circuit breaker permitting only one HALF_OPEN probe at a time."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")

        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Current circuit state (read-only snapshot)."""
        return self._state

    @property
    def consecutive_failures(self) -> int:
        """Current consecutive failure count."""
        return self._consecutive_failures

    @property
    def is_cooling_down(self) -> bool:
        """True when OPEN and recovery_timeout_s has not yet elapsed."""
        if self._state != CircuitState.OPEN or self._opened_at is None:
            return False
        return (time.monotonic() - self._opened_at) < self.recovery_timeout_s

    async def allow_request(self) -> bool:
        """Return True if a request is permitted; enforces single HALF_OPEN probe."""
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                assert self._opened_at is not None
                elapsed = time.monotonic() - self._opened_at
                if elapsed < self.recovery_timeout_s:
                    return False
                # Transition OPEN -> HALF_OPEN and admit exactly one probe.
                self._state = CircuitState.HALF_OPEN
                self._half_open_probe_in_flight = True
                return True

            # State is HALF_OPEN: reject concurrent callers while probe is active.
            if self._half_open_probe_in_flight:
                return False

            self._half_open_probe_in_flight = True
            return True

    async def record_success(self) -> None:
        """Reset circuit to CLOSED on a successful call or probe."""
        async with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False
            self._state = CircuitState.CLOSED

    async def record_failure(self) -> CircuitState:
        """Record a failure and transition to OPEN if threshold is met or probe failed."""
        async with self._lock:
            self._consecutive_failures += 1
            was_half_open = self._state == CircuitState.HALF_OPEN
            self._half_open_probe_in_flight = False

            if was_half_open or self._consecutive_failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()

            return self._state


def classify_exception(exc: Exception) -> NetworkErrorKind:
    """Map network, HTTP, and parsing exceptions into diagnostic NetworkErrorKind."""
    if isinstance(exc, httpx.ConnectTimeout):
        return NetworkErrorKind.CONNECT_TIMEOUT
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout, TimeoutError)):
        return NetworkErrorKind.READ_TIMEOUT
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 429:
            return NetworkErrorKind.RATE_LIMITED
        return NetworkErrorKind.HTTP_STATUS
    if isinstance(exc, ssl.SSLError):
        return NetworkErrorKind.TLS_ERROR

    msg = str(exc).lower()
    if (
        isinstance(exc, socket.gaierror)
        or "name or service not known" in msg
        or "getaddrinfo" in msg
    ):
        return NetworkErrorKind.DNS_ERROR
    if "ssl" in msg or "tls" in msg or "certificate" in msg:
        return NetworkErrorKind.TLS_ERROR
    if "ipv6" in msg or "network is unreachable" in msg:
        return NetworkErrorKind.IPV6_ERROR
    if "ipv4" in msg:
        return NetworkErrorKind.IPV4_ERROR
    if isinstance(exc, httpx.ConnectError):
        return NetworkErrorKind.CONNECT_TIMEOUT
    if isinstance(exc, ValueError):
        return NetworkErrorKind.PARSE_ERROR

    return NetworkErrorKind.UNKNOWN


def _is_retryable(kind: NetworkErrorKind, exc: Exception) -> bool:
    """Determine if a failed attempt should be retried."""
    if kind in {
        NetworkErrorKind.CONNECT_TIMEOUT,
        NetworkErrorKind.READ_TIMEOUT,
        NetworkErrorKind.RATE_LIMITED,
    }:
        return True
    if kind == NetworkErrorKind.HTTP_STATUS and isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return False


def _parse_retry_after_s(exc: Exception) -> float | None:
    if isinstance(exc, httpx.HTTPStatusError):
        raw = exc.response.headers.get("Retry-After")
        if raw:
            try:
                return max(0.0, float(raw.strip()))
            except ValueError:
                return None
    return None


class BaseSearchProvider(ABC):
    """Abstract base class for all search discovery providers."""

    name: str
    supported_categories: set[SearchCategory]

    def __init__(
        self,
        timeout_s: float = 4.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.25,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        health_registry: ProviderHealthRegistry | None = None,
        enabled: bool = True,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.enabled = enabled
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
        )
        self.health_registry = health_registry or ProviderHealthRegistry()
        self.health_registry.register(self.name, enabled=self.enabled)

    @abstractmethod
    async def _execute_search(
        self,
        query: str,
        category: SearchCategory,
        limit: int,
    ) -> tuple[list[ProviderResult], QuotaInfo | None]:
        """Provider-specific search implementation."""

    async def health_check(self) -> bool:
        """Optional lightweight connectivity check."""
        return self.enabled and self.circuit_breaker.state != CircuitState.OPEN

    async def search(
        self,
        query: str,
        category: SearchCategory = SearchCategory.GENERAL,
        limit: int = 10,
    ) -> ProviderSearchOutcome:
        """Execute search with circuit breaker, per-attempt timeout, and backoff+jitter."""
        if not self.enabled:
            return ProviderSearchOutcome(
                provider_name=self.name,
                query=query,
                success=False,
                error_kind=NetworkErrorKind.UNKNOWN,
                error_message="Provider is disabled",
            )

        if not await self.circuit_breaker.allow_request():
            self.health_registry.update_circuit_state(
                self.name,
                self.circuit_breaker.state,
                self.circuit_breaker.consecutive_failures,
            )
            return ProviderSearchOutcome(
                provider_name=self.name,
                query=query,
                success=False,
                error_kind=NetworkErrorKind.CIRCUIT_OPEN,
                error_message="Circuit breaker is open",
            )

        started = time.perf_counter()
        last_exc: Exception | None = None
        last_kind = NetworkErrorKind.UNKNOWN

        for attempt in range(self.max_retries + 1):
            try:
                results, quota = await asyncio.wait_for(
                    self._execute_search(query=query, category=category, limit=limit),
                    timeout=self.timeout_s,
                )
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                await self.circuit_breaker.record_success()
                self.health_registry.record_success(self.name, elapsed_ms, quota=quota)
                return ProviderSearchOutcome(
                    provider_name=self.name,
                    query=query,
                    results=results[:limit],
                    elapsed_ms=elapsed_ms,
                    success=True,
                    quota=quota,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                last_kind = classify_exception(exc)
                should_retry = attempt < self.max_retries and _is_retryable(last_kind, exc)
                logger.warning(
                    "provider_attempt_failed",
                    provider=self.name,
                    attempt=attempt + 1,
                    max_attempts=self.max_retries + 1,
                    error_kind=last_kind.value,
                    error=str(exc),
                    retrying=should_retry,
                )
                if not should_retry:
                    break

                retry_after = _parse_retry_after_s(exc)
                if retry_after is not None:
                    if retry_after > self.timeout_s:
                        break
                    delay = retry_after
                else:
                    delay = self.backoff_base_s * (2**attempt) + random.uniform(0.0, 0.1)  # noqa: S311
                await asyncio.sleep(delay)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        new_state = await self.circuit_breaker.record_failure()
        error_msg = str(last_exc) if last_exc else "Unknown provider failure"
        self.health_registry.record_failure(
            name=self.name,
            error_kind=last_kind,
            error_message=error_msg,
            latency_ms=elapsed_ms,
            circuit_state=new_state,
            consecutive_failures=self.circuit_breaker.consecutive_failures,
        )
        return ProviderSearchOutcome(
            provider_name=self.name,
            query=query,
            elapsed_ms=elapsed_ms,
            success=False,
            error_kind=last_kind,
            error_message=error_msg,
        )
