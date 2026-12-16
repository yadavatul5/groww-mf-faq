"""In-memory per-client rate limit for POST /api/ask (single-worker friendly)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Request


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after_seconds: int = 0


class InMemoryRateLimiter:
    """Sliding-window counter keyed by an opaque client id string.

    Process-local only: resets on restart and is not shared across workers
    or replicas. Adequate for a single-worker portfolio deploy.
    """

    def __init__(self, *, max_requests: int, window_seconds: float) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_id: str, *, now: float | None = None) -> RateLimitDecision:
        """Record one attempt for ``client_id`` and return allow / retry-after."""
        ts = time.monotonic() if now is None else now
        window = self.window_seconds
        with self._lock:
            bucket = self._hits[client_id]
            cutoff = ts - window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + window - ts) + 1)
                return RateLimitDecision(allowed=False, retry_after_seconds=retry_after)
            bucket.append(ts)
            return RateLimitDecision(allowed=True)


def client_id_for_request(request: Request) -> str:
    """Straightforward client id for a single reverse proxy (e.g. Render).

    Prefer the rightmost ``X-Forwarded-For`` hop when the platform sets that
    header; otherwise use the direct peer address. Not a multi-proxy security
    boundary — suitable for a personal portfolio service.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        parts = [part.strip() for part in forwarded.split(",") if part.strip()]
        if parts:
            return parts[-1]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"
