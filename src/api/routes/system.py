"""System health, readiness, and sanitized provider status endpoints."""

import re
import time

from fastapi import APIRouter, Depends, Request

from src.api.rate_limit import enforce_rate_limit
from src.core.models import (
    ErrorResponse,
    HealthResponse,
    ProviderHealthSnapshot,
    ProvidersStatusResponse,
)
from src.monitoring.health import ProviderHealthRegistry

router = APIRouter(tags=["System"])

_IP_OR_HOST_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")


def _sanitize_provider_error(msg: str | None) -> str | None:
    if not msg:
        return None
    sanitized = _IP_OR_HOST_RE.sub("[redacted-ip]", msg)
    return sanitized[:200]


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service liveness and local readiness",
    description="Lightweight health check. Does not query external upstream providers.",
)
async def health_check(request: Request) -> HealthResponse:
    started_at: float = getattr(request.app.state, "started_at", time.monotonic())
    engine = getattr(request.app.state, "engine", None)
    cache = getattr(engine, "cache", None) if engine is not None else None
    cache_ready = True if cache is None else (cache._conn is not None)
    readiness = engine is not None and cache_ready
    return HealthResponse(
        status="ok" if readiness else "degraded",
        liveness=True,
        readiness=readiness,
        cache_ready=cache_ready,
        uptime_s=round(max(0.0, time.monotonic() - started_at), 2),
    )


@router.get(
    "/providers",
    response_model=ProvidersStatusResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
    },
    summary="Provider availability and quota status",
    description="Returns sanitized health, circuit-breaker state, and quota metadata.",
)
async def provider_status(
    request: Request,
    _key_id: str = Depends(enforce_rate_limit),
) -> ProvidersStatusResponse:
    registry: ProviderHealthRegistry | None = getattr(request.app.state, "health_registry", None)
    if registry is None:
        return ProvidersStatusResponse(providers=[])

    sanitized: list[ProviderHealthSnapshot] = []
    for snap in registry.snapshots():
        sanitized.append(
            snap.model_copy(
                update={"last_error": _sanitize_provider_error(snap.last_error)}
            )
        )
    return ProvidersStatusResponse(providers=sanitized)
