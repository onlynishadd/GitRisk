from __future__ import annotations

from collections import deque
import hashlib
import math
import threading
import time
from typing import Callable


def extract_client_ip(
    peer_host: str | None,
    headers: dict[str, str],
    header_name: str | None,
) -> str:
    """Return client IP from the last comma-separated header value or fall back to socket peer."""
    if header_name:
        target_lower = header_name.lower()
        header_val = next(
            (v for k, v in headers.items() if k.lower() == target_lower),
            None,
        )
        if header_val:
            parts = [part.strip() for part in header_val.split(",") if part.strip()]
            if parts:
                return parts[-1]
    return peer_host or "unknown"


def hash_client_id(client_ip: str) -> str:
    """Return privacy-preserving 8-hex-char SHA-256 prefix for logging."""
    return hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:8]


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding-window rate limiter with injectable clock."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}

    def set_clock(self, clock: Callable[[], float] | None) -> None:
        """Replace clock function (for deterministic tests) or restore default."""
        with self._lock:
            self._clock = clock or time.monotonic

    def reset(self) -> None:
        """Clear all stored sliding-window timestamps."""
        with self._lock:
            self._buckets.clear()

    def check(
        self,
        bucket: str,
        client_ip: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Record request if within limit, or return (False, retry_after_seconds)."""
        now = self._clock()
        cutoff = now - float(window_seconds)
        key = (bucket, client_ip)
        with self._lock:
            entries = self._buckets.setdefault(key, deque())
            while entries and entries[0] <= cutoff:
                entries.popleft()
            if len(entries) >= limit:
                retry_after = max(1, math.ceil((entries[0] + window_seconds) - now))
                return False, retry_after
            entries.append(now)
            return True, 0
