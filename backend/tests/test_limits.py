from __future__ import annotations

import asyncio

import pytest

from app.db import Database
from app.limits import (
    QueueFull,
    QueueTimeout,
    RequestQueue,
    TokenBucketLimiter,
    consume_daily_budget,
)


def test_token_bucket_burst_and_refill_with_fake_clock():
    now = [0.0]
    limiter = TokenBucketLimiter(burst=2, rate_per_second=0.5, clock=lambda: now[0])
    assert limiter.check("ip:1")[0] is True
    assert limiter.check("ip:1")[0] is True
    allowed, retry_after = limiter.check("ip:1")
    assert allowed is False
    assert retry_after == 2.0
    assert limiter.check("ip:2")[0] is True
    now[0] = 2.0
    assert limiter.check("ip:1")[0] is True
    assert limiter.check("ip:1")[0] is False


async def test_queue_handoff_and_release():
    queue = RequestQueue(concurrency=1, max_size=1, timeout=0.5)
    first = queue.enqueue()
    assert first.acquired is True
    second = queue.enqueue()
    assert second.position == 1
    with pytest.raises(QueueFull):
        queue.enqueue()

    waiter = asyncio.ensure_future(second.wait(0.5))
    await asyncio.sleep(0)
    assert not waiter.done()
    first.release()
    await waiter
    assert second.acquired is True
    assert queue.active == 1
    second.release()
    second.release()
    assert queue.active == 0


async def test_queue_timeout_removes_waiter():
    queue = RequestQueue(concurrency=1, max_size=2, timeout=1.0)
    first = queue.enqueue()
    second = queue.enqueue()
    third = queue.enqueue()
    with pytest.raises(QueueTimeout):
        await second.wait(0.02)
    assert len(queue.waiters) == 1
    first.release()
    await third.wait(0.2)
    assert third.acquired is True
    assert queue.active == 1
    third.release()
    assert queue.active == 0


def test_daily_budget_is_persisted(tmp_path):
    db = Database(tmp_path / "budget.db")
    assert consume_daily_budget(db, "2026-12-17", 2) == (True, 1)
    assert consume_daily_budget(db, "2026-12-17", 2) == (True, 2)
    assert consume_daily_budget(db, "2026-12-17", 2) == (False, 2)
    assert consume_daily_budget(db, "2026-12-18", 2) == (True, 1)
    assert db.scalar("SELECT count FROM usage_daily WHERE day = '2026-12-17'") == 2
