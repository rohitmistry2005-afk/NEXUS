"""Thread-safe in-memory sliding-window rate limiter for NEXUS API endpoints."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating a single API request against sliding-window quota."""

    allowed: bool
    tier: str
    limit: int
    remaining: int
    retry_after_seconds: int


def classify_rate_limit_tier(method: str, path: str) -> str:
    """Classify endpoint into `heavy` (compute/upload/chat) or `read` tier."""
    norm_method = method.upper()
    norm_path = path.rstrip("/") or "/"
    if norm_method == "POST":
        heavy_exact = {
            "/api/v1/sources/upload",
            "/api/v1/chat",
            "/api/v1/chat/stream",
            "/api/v1/reasoning/verify",
            "/api/v1/graph/query",
        }
        heavy_suffixes = (
            "/ingest",
            "/reprocess",
            "/embed",
            "/reindex",
            "/ocr",
            "/transcribe",
            "/query",
        )
        if (
            norm_path in heavy_exact
            or norm_path.startswith("/api/v1/search/")
            or norm_path.endswith(heavy_suffixes)
        ):
            return "heavy"
    return "read"


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter with separate read and heavy tiers."""

    def __init__(
        self,
        *,
        read_limit: int = 120,
        heavy_limit: int = 30,
        window_seconds: int = 60,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._read_limit = max(1, read_limit)
        self._heavy_limit = max(1, heavy_limit)
        self._window_seconds = max(1, window_seconds)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}

    def check(self, client_key: str, *, method: str, path: str) -> RateLimitDecision:
        """Record request if under limit, otherwise compute Retry-After header cleanly."""
        tier = classify_rate_limit_tier(method, path)
        limit = self._heavy_limit if tier == "heavy" else self._read_limit
        now = float(self._clock())
        cutoff = now - self._window_seconds
        bucket_key = (client_key or "anonymous", tier)

        with self._lock:
            dq = self._buckets.setdefault(bucket_key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                oldest = dq[0]
                retry_after = max(1, int(math.ceil(oldest + self._window_seconds - now)))
                return RateLimitDecision(
                    allowed=False,
                    tier=tier,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            dq.append(now)
            remaining = max(0, limit - len(dq))
            return RateLimitDecision(
                allowed=True,
                tier=tier,
                limit=limit,
                remaining=remaining,
                retry_after_seconds=0,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
