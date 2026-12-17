from __future__ import annotations

import pytest

from app.llm import (
    CircuitBreaker,
    LLMStreamError,
    LLMUnavailable,
    ResilientLLM,
    StubLLM,
)


def make_llm(client, breaker=None, fallback="fallback", first_timeout=0.2, total=2.0):
    return ResilientLLM(
        client,
        primary_model="primary",
        fallback_model=fallback,
        breaker=breaker or CircuitBreaker(3, 60.0),
        first_token_timeout=first_timeout,
        total_timeout=total,
    )


async def collect_text(llm, messages=None, tools=None):
    parts = []
    async for delta in llm.stream(messages or [], tools or []):
        if delta.kind == "token":
            parts.append(delta.text)
    return "".join(parts)


async def test_fallback_when_primary_fails_before_first_token():
    client = StubLLM([{"error": "primary down"}, {"tokens": ["ответ ", "резерва"]}])
    llm = make_llm(client)
    text = await collect_text(llm)
    assert text == "ответ резерва"
    assert [call["model"] for call in client.chat_calls] == ["primary", "fallback"]


async def test_first_token_timeout_triggers_fallback():
    client = StubLLM([{"tokens": [], "hang_after": 0.5}, {"tokens": ["быстрый ответ"]}])
    llm = make_llm(client, first_timeout=0.04, total=1.0)
    text = await collect_text(llm)
    assert text == "быстрый ответ"
    assert [call["model"] for call in client.chat_calls] == ["primary", "fallback"]


async def test_midstream_error_does_not_fall_back():
    client = StubLLM(
        [
            {"tokens": ["начало"], "error_after": "connection reset"},
            {"tokens": ["не должно использоваться"]},
        ]
    )
    llm = make_llm(client)
    parts = []
    with pytest.raises(LLMStreamError):
        async for delta in llm.stream([], []):
            if delta.kind == "token":
                parts.append(delta.text)
    assert "".join(parts) == "начало"
    assert [call["model"] for call in client.chat_calls] == ["primary"]


async def test_breaker_opens_and_skips_broken_model():
    now = [0.0]
    breaker = CircuitBreaker(failures=2, recovery_seconds=60.0, clock=lambda: now[0])
    client = StubLLM(
        [
            {"error": "e1"},
            {"tokens": ["ok1"]},
            {"error": "e2"},
            {"tokens": ["ok2"]},
            {"tokens": ["ok3"]},
            {"tokens": ["ok4"]},
        ]
    )
    llm = make_llm(client, breaker=breaker)
    assert await collect_text(llm) == "ok1"
    assert await collect_text(llm) == "ok2"
    assert breaker.is_open("primary")
    assert await collect_text(llm) == "ok3"
    assert [call["model"] for call in client.chat_calls] == ["primary", "fallback", "primary", "fallback", "fallback"]
    now[0] = 61.0
    assert await collect_text(llm) == "ok4"
    assert client.chat_calls[-1]["model"] == "primary"
    assert not breaker.is_open("primary")


async def test_all_models_blocked_raises_unavailable():
    breaker = CircuitBreaker(failures=1, recovery_seconds=60.0)
    breaker.record_failure("primary")
    breaker.record_failure("fallback")
    llm = make_llm(StubLLM([{"tokens": ["не должно"]}]), breaker=breaker)
    with pytest.raises(LLMUnavailable):
        await collect_text(llm)


async def test_complete_uses_fallback():
    client = StubLLM([], summary_text="сводка")
    client.complete_failures = 1
    llm = make_llm(client)
    assert await llm.complete([{"role": "user", "content": "сожми"}]) == "сводка"
    assert [call["model"] for call in client.complete_calls] == ["primary", "fallback"]
