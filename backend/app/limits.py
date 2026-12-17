from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from datetime import datetime, timezone
from typing import Callable

from .db import Database


class QueueFull(Exception):
    pass


class QueueTimeout(Exception):
    pass


class TokenBucketLimiter:
    def __init__(self, burst: int, rate_per_second: float, clock: Callable[[], float] | None = None):
        self.burst = float(burst)
        self.rate = float(rate_per_second)
        self._clock = clock or time.monotonic
        self._state: dict[str, tuple[float, float]] = {}

    def check(self, key: str) -> tuple[bool, float]:
        now = self._clock()
        tokens, updated = self._state.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - updated) * self.rate)
        if tokens >= 1.0:
            self._state[key] = (tokens - 1.0, now)
            return True, 0.0
        self._state[key] = (tokens, now)
        retry_after = (1.0 - tokens) / self.rate if self.rate > 0 else 1.0
        return False, max(1.0, math.ceil(retry_after))


class Ticket:
    def __init__(self, queue: "RequestQueue", position: int, future: asyncio.Future | None):
        self._queue = queue
        self.position = position
        self._future = future
        self.acquired = future is None
        self._done = False

    async def wait(self, timeout: float) -> None:
        if self._done:
            return
        if self._future is None:
            self.acquired = True
            self._done = True
            return
        try:
            await asyncio.wait_for(self._future, timeout=timeout)
        except asyncio.TimeoutError:
            self._queue._remove_waiter(self._future)
            self._done = True
            raise QueueTimeout()
        except asyncio.CancelledError:
            self._queue._remove_waiter(self._future)
            self._done = True
            raise
        self.acquired = True
        self._done = True

    def release(self) -> None:
        if self.acquired:
            self.acquired = False
            self._queue._release()


class RequestQueue:
    def __init__(self, concurrency: int, max_size: int, timeout: float):
        self.concurrency = concurrency
        self.max_size = max_size
        self.timeout = timeout
        self.active = 0
        self.waiters: deque[asyncio.Future] = deque()

    def enqueue(self) -> Ticket:
        if self.active < self.concurrency and not self.waiters:
            self.active += 1
            return Ticket(self, position=0, future=None)
        if len(self.waiters) >= self.max_size:
            raise QueueFull()
        future = asyncio.get_running_loop().create_future()
        self.waiters.append(future)
        return Ticket(self, position=len(self.waiters), future=future)

    def _remove_waiter(self, future: asyncio.Future) -> None:
        try:
            self.waiters.remove(future)
        except ValueError:
            pass
        # Если слот уже был передан этому ожидающему, возвращаем его дальше.
        if future.done() and not future.cancelled():
            self._release()

    def _release(self) -> None:
        while self.waiters:
            future = self.waiters.popleft()
            if not future.done():
                future.set_result(None)
                return
        self.active = max(0, self.active - 1)


def utc_day(now: datetime | None = None) -> str:
    current = now or datetime.now(timezone.utc)
    return current.strftime("%Y-%m-%d")


def seconds_to_next_day(now: datetime | None = None) -> int:
    current = now or datetime.now(timezone.utc)
    tomorrow = datetime(current.year, current.month, current.day, tzinfo=timezone.utc).timestamp() + 86400
    return max(1, math.ceil(tomorrow - current.timestamp()))


def consume_daily_budget(db: Database, day: str, limit: int, amount: int = 1) -> tuple[bool, int]:
    with db.session() as conn:
        row = conn.execute("SELECT count FROM usage_daily WHERE day = ?", (day,)).fetchone()
        used = int(row["count"]) if row else 0
        if used + amount > limit:
            return False, used
        conn.execute(
            "INSERT INTO usage_daily(day, count) VALUES (?, ?) "
            "ON CONFLICT(day) DO UPDATE SET count = count + excluded.count",
            (day, amount),
        )
        return True, used + amount
