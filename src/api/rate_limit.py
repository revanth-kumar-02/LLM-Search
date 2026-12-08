"""Process-local, memory-bounded sliding-window rate limiter."""

import math
import time
from collections import OrderedDict, deque

from fastapi import Depends, HTTPException, Request, status

from src.api.auth import require_api_key
from src.config.settings import Settings, get_settings


class InMemoryRateLimiter:
    """Process-local sliding-window rate limiter keyed by hashed API-key identity.

    Note: Limits are process-local (single Uvicorn worker in target deployment) and
    never trust client-supplied X-Forwarded-For / Forwarded headers.
    """

    def __init__(
        self,
        rpm: int = 60,
        window_s: float = 60.0,
        max_tracked_keys: int = 1000,
    ) -> None:
        self.rpm = max(1, rpm)
        self.window_s = max(1.0, window_s)
        self.max_tracked_keys = max(1, max_tracked_keys)
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key_id: str, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for key_id."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_s

        bucket = self._buckets.get(key_id)
        if bucket is None:
            if len(self._buckets) >= self.max_tracked_keys:
                self._buckets.popitem(last=False)
            bucket = deque()
            self._buckets[key_id] = bucket
        else:
            self._buckets.move_to_end(key_id)

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.rpm:
            oldest = bucket[0]
            retry_after = max(1, math.ceil((oldest + self.window_s) - ts))
            return False, retry_after

        bucket.append(ts)
        return True, 0

    @property
    def tracked_key_count(self) -> int:
        """Current number of tracked key identities (bounded by max_tracked_keys)."""
        return len(self._buckets)


async def enforce_rate_limit(
    request: Request,
    key_id: str = Depends(require_api_key),
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> str:
    """FastAPI dependency enforcing per-key RPM rate limiting with Retry-After."""
    limiter: InMemoryRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        app_settings: Settings = getattr(request.app.state, "settings", settings)
        limiter = InMemoryRateLimiter(rpm=app_settings.rate_limit_rpm)
        request.app.state.rate_limiter = limiter

    allowed, retry_after = limiter.check(key_id)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return key_id
