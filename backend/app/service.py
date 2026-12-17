from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator

from .config import Settings
from .context import build_context
from .db import Database
from .limits import (
    QueueFull,
    QueueTimeout,
    RequestQueue,
    Ticket,
    TokenBucketLimiter,
    consume_daily_budget,
    seconds_to_next_day,
    utc_day,
)
from .llm import LLMStreamError, LLMUnavailable, ResilientLLM
from .retrieval import Retriever, SearchHit
from .tokens import truncate_to_tokens
from .tools import TOOL_SCHEMAS, ToolExecutor

MAX_STORED_MESSAGE_CHARS = 4000


def format_sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extractive_answer(hits: list[SearchHit]) -> str | None:
    if not hits:
        return None
    parts = [
        "Генерация ответа временно недоступна. Вот найденные фрагменты документации:\n"
    ]
    for hit in hits[:3]:
        snippet = truncate_to_tokens(hit.text, 110)
        parts.append(f"[{hit.doc_id}#{hit.anchor}] {hit.title}. {snippet}")
    parts.append("Это выжимка из документации, а не сгенерированный ответ.")
    return "\n\n".join(parts)


@dataclass
class AdmissionError:
    status_code: int
    code: str
    message: str
    retry_after: int


class ChatService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        retriever: Retriever,
        llm: ResilientLLM,
        tools: ToolExecutor,
        limiter: TokenBucketLimiter,
        queue: RequestQueue,
    ):
        self.settings = settings
        self.db = db
        self.retriever = retriever
        self.llm = llm
        self.tools = tools
        self.limiter = limiter
        self.queue = queue

    def get_stored_answer(self, request_id: str, session_id: str) -> dict | None:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM answers WHERE request_id = ?", (request_id,)).fetchone()
        if not row or row["session_id"] != session_id:
            return None
        return {
            "answer": row["answer"],
            "citations": json.loads(row["citations_json"]),
            "fallback": bool(row["fallback"]),
        }

    def admit(self, ip: str, session_id: str) -> AdmissionError | None:
        for key in (f"ip:{ip}", f"session:{session_id}"):
            allowed, retry_after = self.limiter.check(key)
            if not allowed:
                return AdmissionError(429, "rate_limited", "Слишком много запросов. Повторите позже.", int(retry_after))
        day = utc_day()
        allowed, _used = consume_daily_budget(self.db, day, self.settings.limits.daily_budget)
        if not allowed:
            return AdmissionError(
                429,
                "daily_budget_exceeded",
                "Дневной лимит запросов исчерпан.",
                seconds_to_next_day(),
            )
        return None

    def register_request(self, request_id: str, session_id: str, ip: str) -> None:
        with self.db.session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO request_log(request_id, session_id, ip, status, created_at) VALUES (?, ?, ?, 'queued', ?)",
                (request_id, session_id, ip, _now_iso()),
            )

    def enqueue(self) -> Ticket | None:
        try:
            return self.queue.enqueue()
        except QueueFull:
            return None

    def _finish_log(self, request_id: str, status: str) -> None:
        with self.db.session() as conn:
            conn.execute(
                "UPDATE request_log SET status = ?, finished_at = ? WHERE request_id = ?",
                (status, _now_iso(), request_id),
            )

    def _load_history(self, session_id: str) -> tuple[list[dict], dict | None]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT id, role, content FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,)
            ).fetchall()
            summary_row = conn.execute("SELECT text, covered_until_id FROM summaries WHERE session_id = ?", (session_id,)).fetchone()
        history = [{"id": int(row["id"]), "role": row["role"], "content": row["content"]} for row in rows]
        summary = {"text": summary_row["text"], "covered_until_id": int(summary_row["covered_until_id"])} if summary_row else None
        return history, summary

    async def _maybe_update_summary(self, session_id: str, history: list[dict], summary: dict | None) -> str | None:
        budget = self.settings.budget
        if len(history) <= budget.history_messages:
            return summary["text"] if summary else None
        older = history[: -budget.history_messages]
        covered = summary["covered_until_id"] if summary else 0
        fresh = [item for item in older if item["id"] > covered]
        if not fresh:
            return summary["text"] if summary else None
        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in fresh)
        transcript = transcript[:6000]
        prompt = [
            {
                "role": "system",
                "content": "Сожми фрагмент диалога службы поддержки в краткую сводку на русском. Сохрани факты, идентификаторы и принятые решения. Не добавляй новых фактов.",
            },
            {
                "role": "user",
                "content": (f"Предыдущая сводка:\n{summary['text']}\n\n" if summary else "") + f"Новые реплики:\n{transcript}",
            },
        ]
        try:
            text = await self.llm.complete(prompt)
        except Exception:
            return summary["text"] if summary else None
        text = truncate_to_tokens(text.strip(), budget.summary)
        if not text:
            return summary["text"] if summary else None
        with self.db.session() as conn:
            conn.execute(
                "INSERT INTO summaries(session_id, text, covered_until_id) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET text = excluded.text, covered_until_id = excluded.covered_until_id",
                (session_id, text, fresh[-1]["id"]),
            )
        return text

    async def _run(self, request_id: str, session_id: str, message: str) -> AsyncIterator[dict]:
        history, summary_row = self._load_history(session_id)
        summary_text = await self._maybe_update_summary(session_id, history, summary_row)

        try:
            hits = await asyncio.to_thread(self.retriever.search, message)
        except Exception:
            hits = []
            yield {"type": "error", "request_id": request_id, "code": "retrieval_failed", "message": "Поиск по документации недоступен."}

        bundle = build_context(
            question=message,
            history=history,
            summary=summary_text,
            hits=hits,
            tools=TOOL_SCHEMAS,
            budget=self.settings.budget,
        )
        for citation in bundle.citations:
            yield {"type": "citation", "request_id": request_id, **citation}

        messages: list[dict] = list(bundle.messages)
        answer_parts: list[str] = []
        fallback_used = False
        status = "completed"

        for step in range(self.settings.max_agent_steps):
            tool_calls = None
            step_text: list[str] = []
            try:
                async for delta in self.llm.stream(messages, TOOL_SCHEMAS):
                    if delta.kind == "token":
                        step_text.append(delta.text)
                        answer_parts.append(delta.text)
                        yield {"type": "token", "request_id": request_id, "text": delta.text}
                    elif delta.kind == "tool_calls":
                        tool_calls = delta.tool_calls
            except LLMUnavailable:
                fallback_text = extractive_answer(hits) or "Генерация ответа недоступна, а в документации подходящих фрагментов нет. Попробуйте позже."
                answer_parts.append(fallback_text)
                fallback_used = True
                status = "fallback"
                yield {"type": "token", "request_id": request_id, "text": fallback_text}
                break
            except LLMStreamError:
                yield {"type": "error", "request_id": request_id, "code": "llm_stream_failed", "message": "Модель прервала ответ."}
                if not answer_parts:
                    fallback_text = extractive_answer(hits) or "Не удалось получить ответ. Попробуйте позже."
                    answer_parts.append(fallback_text)
                    fallback_used = True
                    status = "fallback"
                    yield {"type": "token", "request_id": request_id, "text": fallback_text}
                else:
                    status = "stream_failed"
                break

            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(step_text),
                        "tool_calls": [
                            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                            for call in tool_calls
                        ],
                    }
                )
                for call in tool_calls:
                    yield {
                        "type": "tool_start",
                        "request_id": request_id,
                        "id": call.id,
                        "tool": call.name,
                        "arguments": call.arguments,
                    }
                    result = await self.tools.execute(call.name, call.arguments, request_id)
                    yield {
                        "type": "tool_result",
                        "request_id": request_id,
                        "id": call.id,
                        "tool": call.name,
                        "status": result.status,
                        "content": result.content,
                        "duration_ms": round(result.duration_ms, 2),
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": call.name,
                            "content": json.dumps(result.content, ensure_ascii=False),
                        }
                    )
                continue

            status = "completed"
            break
        else:
            note = "\n\nДостигнут лимит шагов вызова инструментов, ответ может быть неполным."
            answer_parts.append(note)
            status = "step_limit"
            yield {"type": "token", "request_id": request_id, "text": note}

        final_answer = "".join(answer_parts).strip()
        self._save_answer(request_id, session_id, message, final_answer, bundle.citations, fallback_used, status)
        yield {
            "type": "done",
            "request_id": request_id,
            "status": status,
            "fallback": fallback_used,
            "citations": bundle.citations,
        }

    def _save_answer(
        self,
        request_id: str,
        session_id: str,
        question: str,
        answer: str,
        citations: list[dict],
        fallback_used: bool,
        status: str,
    ) -> None:
        now = _now_iso()
        with self.db.session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO answers(request_id, session_id, answer, citations_json, fallback, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (request_id, session_id, answer, json.dumps(citations, ensure_ascii=False), int(fallback_used), now),
            )
            conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (session_id, question[:MAX_STORED_MESSAGE_CHARS], now),
            )
            conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (session_id, answer[:MAX_STORED_MESSAGE_CHARS], now),
            )
            conn.execute(
                "UPDATE request_log SET status = ?, finished_at = ? WHERE request_id = ?",
                (status, now, request_id),
            )

    async def _pipeline(self, request_id: str, session_id: str, message: str, ticket: Ticket) -> AsyncIterator[dict]:
        status = "completed"
        yield {"type": "queue", "request_id": request_id, "position": ticket.position}
        try:
            await ticket.wait(self.queue.timeout)
        except QueueTimeout:
            self._finish_log(request_id, "queue_timeout")
            yield {
                "type": "error",
                "request_id": request_id,
                "code": "queue_timeout",
                "message": "Запрос слишком долго ждал в очереди. Повторите позже.",
            }
            yield {"type": "done", "request_id": request_id, "status": "queue_timeout", "fallback": False, "citations": []}
            return
        try:
            async for event in self._run(request_id, session_id, message):
                if event.get("type") == "done":
                    status = str(event.get("status", "completed"))
                yield event
        except asyncio.CancelledError:
            self._finish_log(request_id, "aborted")
            raise
        except Exception:
            self._finish_log(request_id, "failed")
            yield {
                "type": "error",
                "request_id": request_id,
                "code": "internal_error",
                "message": "Внутренняя ошибка сервера.",
            }
            yield {"type": "done", "request_id": request_id, "status": "failed", "fallback": False, "citations": []}
        finally:
            ticket.release()

    async def _heartbeat(self, source: AsyncIterator[dict], request_id: str) -> AsyncIterator[dict]:
        interval = self.settings.limits.heartbeat_seconds
        iterator = source.__aiter__()
        task = asyncio.ensure_future(anext(iterator))
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=interval)
                if not done:
                    yield {"type": "heartbeat", "request_id": request_id}
                    continue
                try:
                    item = task.result()
                except StopAsyncIteration:
                    break
                yield item
                task = asyncio.ensure_future(anext(iterator))
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass
            await iterator.aclose()

    async def stream(self, request_id: str, session_id: str, message: str, ticket: Ticket) -> AsyncIterator[str]:
        stream = self._heartbeat(self._pipeline(request_id, session_id, message, ticket), request_id)
        try:
            async for event in stream:
                yield format_sse(event)
        finally:
            await stream.aclose()

    async def replay(self, request_id: str, stored: dict) -> AsyncIterator[str]:
        for citation in stored["citations"]:
            yield format_sse({"type": "citation", "request_id": request_id, **citation})
        if stored["answer"]:
            yield format_sse({"type": "token", "request_id": request_id, "text": stored["answer"]})
        yield format_sse(
            {
                "type": "done",
                "request_id": request_id,
                "status": "replayed",
                "fallback": stored["fallback"],
                "citations": stored["citations"],
                "replayed": True,
            }
        )
