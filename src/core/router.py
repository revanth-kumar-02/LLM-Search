"""ProviderRouter for intent-based provider selection and circuit-breaker filtering."""

from dataclasses import dataclass, field

from src.core.models import SearchCategory
from src.providers.base import BaseSearchProvider


@dataclass(frozen=True)
class RouteRule:
    """Primary and fallback provider names for a SearchCategory."""

    primary: tuple[str, ...]
    fallback: tuple[str, ...] = ()


DEFAULT_ROUTING_TABLE: dict[SearchCategory, RouteRule] = {
    SearchCategory.GENERAL: RouteRule(
        primary=("searxng", "wikipedia"),
        fallback=("stackexchange", "github"),
    ),
    SearchCategory.NEWS: RouteRule(
        primary=("searxng",),
        fallback=("wikipedia",),
    ),
    SearchCategory.ACADEMIC: RouteRule(
        primary=("crossref", "arxiv", "wikipedia"),
        fallback=("searxng",),
    ),
    SearchCategory.CODE: RouteRule(
        primary=("github", "stackexchange"),
        fallback=("searxng", "wikipedia"),
    ),
}


@dataclass
class RoutingPlan:
    """Resolved provider lists and any skipped providers with reasons."""

    category: SearchCategory
    primary: list[BaseSearchProvider] = field(default_factory=list)
    fallback: list[BaseSearchProvider] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


class ProviderRouter:
    """Selects primary and fallback providers based on intent and live availability."""

    def __init__(
        self,
        routing_table: dict[SearchCategory, RouteRule] | None = None,
    ) -> None:
        self.routing_table = routing_table or dict(DEFAULT_ROUTING_TABLE)

    def route(
        self,
        category: SearchCategory,
        providers: dict[str, BaseSearchProvider],
    ) -> RoutingPlan:
        """Select available primary and fallback providers for the given category."""
        rule = self.routing_table.get(
            category,
            self.routing_table[SearchCategory.GENERAL],
        )
        plan = RoutingPlan(category=category)

        for name in rule.primary:
            provider = self._check_available(name, providers, plan.skipped)
            if provider is not None:
                plan.primary.append(provider)

        for name in rule.fallback:
            if any(p.name == name for p in plan.primary):
                continue
            provider = self._check_available(name, providers, plan.skipped)
            if provider is not None:
                plan.fallback.append(provider)

        return plan

    @staticmethod
    def _check_available(
        name: str,
        providers: dict[str, BaseSearchProvider],
        skipped: dict[str, str],
    ) -> BaseSearchProvider | None:
        provider = providers.get(name)
        if provider is None:
            skipped[name] = "not_configured"
            return None
        if not provider.enabled:
            skipped[name] = "disabled"
            return None
        if provider.circuit_breaker.is_cooling_down:
            skipped[name] = "circuit_open"
            return None
        return provider
