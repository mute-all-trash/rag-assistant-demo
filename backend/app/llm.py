from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

import httpx


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    pass


class LLMStreamError(LLMError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class StreamDelta:
    kind: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class OllamaClient:
    backend = "ollama"

    def __init__(self, base_url: str, num_ctx: int = 8192, temperature: float = 0.1, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout

    async def _stream_payload(self, payload: dict) -> AsyncIterator[dict]:
        timeout = httpx.Timeout(self.timeout, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        raise LLMError(f"ollama status {response.status_code}: {body[:300]}")
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise LLMError("ollama returned malformed JSON line") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama transport error: {exc}") from exc

    async def stream_chat(self, messages: list[dict], tools: list[dict], model: str) -> AsyncIterator[StreamDelta]:
        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        if tools:
            payload["tools"] = tools
        tool_calls: list[ToolCall] = []
        async for chunk in self._stream_payload(payload):
            message = chunk.get("message") or {}
            content = message.get("content") or ""
            if content:
                yield StreamDelta(kind="token", text=content)
            for index, raw_call in enumerate(message.get("tool_calls") or []):
                function = raw_call.get("function") or {}
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                tool_calls.append(
                    ToolCall(
                        id=str(raw_call.get("id") or f"call-{len(tool_calls)}-{index}"),
                        name=str(function.get("name") or ""),
                        arguments=arguments if isinstance(arguments, dict) else {},
                    )
                )
            if chunk.get("error"):
                raise LLMError(str(chunk["error"]))
            if chunk.get("done"):
                break
        if tool_calls:
            yield StreamDelta(kind="tool_calls", tool_calls=tool_calls)
        yield StreamDelta(kind="done")

    async def complete(self, messages: list[dict], model: str) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        parts: list[str] = []
        async for chunk in self._stream_payload(payload):
            message = chunk.get("message") or {}
            content = message.get("content") or ""
            if content:
                parts.append(content)
            if chunk.get("error"):
                raise LLMError(str(chunk["error"]))
            if chunk.get("done"):
                break
        return "".join(parts).strip()


class StubLLM:
    """Сценарная модель для тестов и CI: отдаёт заранее заданные ходы без сети."""

    backend = "stub"

    def __init__(self, turns: list[dict] | None = None, summary_text: str = "Краткая сводка предыдущих реплик."):
        self.turns = list(turns or [])
        self.summary_text = summary_text
        self.complete_failures = 0
        self.chat_calls: list[dict] = []
        self.complete_calls: list[dict] = []

    async def stream_chat(self, messages: list[dict], tools: list[dict], model: str) -> AsyncIterator[StreamDelta]:
        self.chat_calls.append({"messages": messages, "tools": tools, "model": model})
        turn = self.turns.pop(0) if self.turns else {"tokens": ["Ответ по умолчанию."]}
        if turn.get("error"):
            raise LLMError(turn["error"])
        if turn.get("hang_after") is not None:
            for token in turn.get("tokens", []):
                yield StreamDelta(kind="token", text=token)
            await asyncio.sleep(turn["hang_after"])
        if turn.get("tool_calls"):
            calls = [
                ToolCall(id=call.get("id", f"call-{i}"), name=call["name"], arguments=call.get("arguments", {}))
                for i, call in enumerate(turn["tool_calls"])
            ]
            yield StreamDelta(kind="tool_calls", tool_calls=calls)
            yield StreamDelta(kind="done")
            return
        for token in turn.get("tokens", []):
            yield StreamDelta(kind="token", text=token)
        if turn.get("error_after"):
            raise LLMError(turn["error_after"])
        yield StreamDelta(kind="done")

    async def complete(self, messages: list[dict], model: str) -> str:
        self.complete_calls.append({"messages": messages, "model": model})
        if self.complete_failures > 0:
            self.complete_failures -= 1
            raise LLMError("summary failed")
        if self.summary_text is None:
            raise LLMError("summary disabled")
        return self.summary_text


class CircuitBreaker:
    def __init__(self, failures: int = 3, recovery_seconds: float = 60.0, clock: Callable[[], float] | None = None):
        self.failures_threshold = failures
        self.recovery_seconds = recovery_seconds
        self._clock = clock or time.monotonic
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def can_attempt(self, model: str) -> bool:
        opened_at = self._opened_at.get(model)
        if opened_at is None:
            return True
        if self._clock() - opened_at >= self.recovery_seconds:
            return True
        return False

    def record_success(self, model: str) -> None:
        self._failures.pop(model, None)
        self._opened_at.pop(model, None)

    def record_failure(self, model: str) -> None:
        count = self._failures.get(model, 0) + 1
        self._failures[model] = count
        if count >= self.failures_threshold:
            self._opened_at[model] = self._clock()

    def is_open(self, model: str) -> bool:
        return not self.can_attempt(model)


class ResilientLLM:
    def __init__(
        self,
        client,
        primary_model: str,
        fallback_model: str | None,
        breaker: CircuitBreaker,
        first_token_timeout: float,
        total_timeout: float,
    ):
        self.client = client
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.breaker = breaker
        self.first_token_timeout = first_token_timeout
        self.total_timeout = total_timeout

    def _models(self) -> list[str]:
        models = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models.append(self.fallback_model)
        return models

    async def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator[StreamDelta]:
        last_error: Exception | None = None
        tried = False
        for model in self._models():
            if not self.breaker.can_attempt(model):
                continue
            tried = True
            iterator = self.client.stream_chat(messages, tools, model).__aiter__()
            produced = False
            deadline = asyncio.get_running_loop().time() + self.total_timeout
            try:
                first = True
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    wait_for = min(remaining, self.first_token_timeout) if first else remaining
                    try:
                        delta = await asyncio.wait_for(anext(iterator), timeout=wait_for)
                    except StopAsyncIteration:
                        break
                    first = False
                    if delta.kind == "token" or delta.kind == "tool_calls":
                        produced = True
                    yield delta
                self.breaker.record_success(model)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if produced:
                    self.breaker.record_failure(model)
                    raise LLMStreamError(f"model {model} failed mid-stream: {exc}") from exc
                last_error = exc
                self.breaker.record_failure(model)
                continue
        if not tried:
            raise LLMUnavailable("all models are blocked by circuit breaker")
        raise LLMUnavailable(str(last_error) if last_error else "no model available")

    async def complete(self, messages: list[dict]) -> str:
        last_error: Exception | None = None
        for model in self._models():
            if not self.breaker.can_attempt(model):
                continue
            try:
                text = await asyncio.wait_for(self.client.complete(messages, model), timeout=self.total_timeout)
                self.breaker.record_success(model)
                return text
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
                self.breaker.record_failure(model)
        raise LLMUnavailable(str(last_error) if last_error else "no model available")
