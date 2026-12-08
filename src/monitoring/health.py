"""Provider health, circuit-state, latency, and quota tracking."""

from dataclasses import dataclass, field

from src.core.models import (
    CircuitState,
    NetworkErrorKind,
    ProviderHealthSnapshot,
    QuotaInfo,
)


@dataclass
class _ProviderMetrics:
    name: str
    enabled: bool = True
    circuit_state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    total_latency_ms: float = 0.0
    last_error: str | None = None
    last_error_kind: NetworkErrorKind | None = None
    quota: QuotaInfo | None = None


@dataclass
class ProviderHealthRegistry:
    """In-memory registry of provider health and upstream quota metrics."""

    _providers: dict[str, _ProviderMetrics] = field(default_factory=dict)

    def register(self, name: str, enabled: bool = True) -> None:
        """Register a provider if not already present."""
        if name not in self._providers:
            self._providers[name] = _ProviderMetrics(name=name, enabled=enabled)
        else:
            self._providers[name].enabled = enabled

    def _get_or_create(self, name: str) -> _ProviderMetrics:
        if name not in self._providers:
            self._providers[name] = _ProviderMetrics(name=name)
        return self._providers[name]

    def record_success(
        self,
        name: str,
        latency_ms: float,
        quota: QuotaInfo | None = None,
    ) -> None:
        """Record a successful provider search call."""
        metrics = self._get_or_create(name)
        metrics.total_requests += 1
        metrics.consecutive_failures = 0
        metrics.total_latency_ms += max(0.0, latency_ms)
        metrics.circuit_state = CircuitState.CLOSED
        if quota is not None:
            metrics.quota = quota

    def record_failure(
        self,
        name: str,
        error_kind: NetworkErrorKind,
        error_message: str,
        latency_ms: float,
        circuit_state: CircuitState,
        consecutive_failures: int,
        quota: QuotaInfo | None = None,
    ) -> None:
        """Record a failed provider search call."""
        metrics = self._get_or_create(name)
        metrics.total_requests += 1
        metrics.total_failures += 1
        metrics.consecutive_failures = consecutive_failures
        metrics.total_latency_ms += max(0.0, latency_ms)
        metrics.last_error = error_message
        metrics.last_error_kind = error_kind
        metrics.circuit_state = circuit_state
        if quota is not None:
            metrics.quota = quota

    def update_circuit_state(
        self,
        name: str,
        state: CircuitState,
        consecutive_failures: int,
    ) -> None:
        """Synchronize circuit-breaker state without incrementing request counters."""
        metrics = self._get_or_create(name)
        metrics.circuit_state = state
        metrics.consecutive_failures = consecutive_failures

    def get_snapshot(self, name: str) -> ProviderHealthSnapshot:
        """Return a Pydantic snapshot for a single provider."""
        m = self._get_or_create(name)
        avg = m.total_latency_ms / m.total_requests if m.total_requests > 0 else 0.0
        return ProviderHealthSnapshot(
            name=m.name,
            enabled=m.enabled,
            circuit_state=m.circuit_state,
            consecutive_failures=m.consecutive_failures,
            total_requests=m.total_requests,
            total_failures=m.total_failures,
            last_error=m.last_error,
            last_error_kind=m.last_error_kind,
            avg_latency_ms=round(avg, 2),
            quota=m.quota,
        )

    def snapshots(self) -> list[ProviderHealthSnapshot]:
        """Return health snapshots for all registered providers."""
        return [self.get_snapshot(name) for name in sorted(self._providers)]
