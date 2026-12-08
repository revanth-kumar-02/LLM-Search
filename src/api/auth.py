"""Constant-time API-key authentication for REST and remote MCP endpoints."""

import hashlib
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from src.config.settings import Settings, get_settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def hash_api_key(raw_key: str) -> str:
    """Return a non-reversible short identifier for rate limiting and logging."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]


def verify_api_key_constant_time(candidate: str, configured_keys: list[str]) -> str | None:
    """Compare candidate against all configured keys in constant time; return key_id or None."""
    if not candidate or not configured_keys:
        return None

    matched_key: str | None = None
    candidate_bytes = candidate.encode("utf-8")
    for valid_key in configured_keys:
        if secrets.compare_digest(candidate_bytes, valid_key.encode("utf-8")):
            matched_key = valid_key
    return hash_api_key(matched_key) if matched_key is not None else None


async def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Security(_api_key_header)] = None,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer_scheme)] = None,
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> str:
    """FastAPI dependency enforcing X-API-Key or Bearer authentication."""
    app_settings: Settings = getattr(request.app.state, "settings", settings)
    configured = app_settings.parsed_api_keys

    # Fail closed if no API keys are configured (especially in production).
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication unavailable: no API keys configured",
            headers={"WWW-Authenticate": "Bearer"},
        )

    candidate = x_api_key or (bearer.credentials if bearer is not None else None)
    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    key_id = verify_api_key_constant_time(candidate, configured)
    if key_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    request.state.api_key_id = key_id
    return key_id
