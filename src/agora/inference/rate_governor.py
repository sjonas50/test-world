"""Per-provider rate governing for the synchronized PHASE-3 fan-out.

All awake agents act within the same tick window; without governing, a fan-out
of N agents trips frontier rate limits in under a second. A token bucket per
provider plus a small random jitter spreads the burst. The clock is injectable
so the bucket math is testable without real time.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable

Clock = Callable[[], float]


class TokenBucket:
    """A classic token bucket. ``rate`` tokens/sec, capped at ``capacity``."""

    def __init__(self, rate: float, capacity: float, *, clock: Clock = time.monotonic) -> None:
        self._rate = rate
        self._capacity = capacity
        self._clock = clock
        self._tokens = capacity
        self._last = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last = now

    def try_acquire(self, n: float = 1.0) -> bool:
        """Non-blocking acquire. Returns True if ``n`` tokens were available."""
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    @property
    def tokens(self) -> float:
        self._refill()
        return self._tokens

    def _time_until(self, n: float) -> float:
        self._refill()
        if self._tokens >= n:
            return 0.0
        return (n - self._tokens) / self._rate

    async def acquire(self, n: float = 1.0) -> None:
        """Block until ``n`` tokens are available, then consume them."""
        async with self._lock:
            while True:
                wait = self._time_until(n)
                if wait <= 0:
                    self._tokens -= n
                    return
                await asyncio.sleep(wait)


class RateGovernor:
    """Per-provider token buckets + a global concurrency cap + acquire jitter."""

    def __init__(
        self,
        rates: dict[str, tuple[float, float]],
        *,
        global_concurrency: int = 16,
        max_jitter: float = 2.0,
    ) -> None:
        self._buckets = {p: TokenBucket(rate, cap) for p, (rate, cap) in rates.items()}
        self._sem = asyncio.Semaphore(global_concurrency)
        self._max_jitter = max_jitter

    def bucket(self, provider: str) -> TokenBucket | None:
        return self._buckets.get(provider)

    async def acquire(self, provider: str) -> None:
        """Wait for a global slot, the provider's token, plus a small jitter."""
        await self._sem.acquire()
        bucket = self._buckets.get(provider)
        if bucket is not None:
            await bucket.acquire()
        if self._max_jitter > 0:
            await asyncio.sleep(random.uniform(0, self._max_jitter))

    def release(self) -> None:
        self._sem.release()
