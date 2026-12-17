from __future__ import annotations

import asyncio
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .db import Database


class GetAccountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^ACC-\d{4}$")


class ListTicketsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^ACC-\d{4}$")
    limit: int = Field(default=5, ge=1, le=10)


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^ACC-\d{4}$")
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=3, max_length=2000)


ARG_MODELS: dict[str, type[BaseModel]] = {
    "get_account": GetAccountArgs,
    "list_tickets": ListTicketsArgs,
    "create_ticket": CreateTicketArgs,
}

READ_ONLY_TOOLS = {"get_account", "list_tickets"}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Вернуть карточку аккаунта клиента по идентификатору.",
            "parameters": {
                "type": "object",
                "properties": {"account_id": {"type": "string", "description": "Идентификатор вида ACC-1001"}},
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tickets",
            "description": "Вернуть последние заявки аккаунта клиента.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Идентификатор вида ACC-1001"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Предложить создать заявку. Сервер вернёт запрос на подтверждение пользователя.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Идентификатор вида ACC-1001"},
                    "subject": {"type": "string", "description": "Тема заявки"},
                    "body": {"type": "string", "description": "Описание проблемы"},
                },
                "required": ["account_id", "subject", "body"],
                "additionalProperties": False,
            },
        },
    },
]


class ConfirmationNotFound(Exception):
    pass


class ConfirmationConflict(Exception):
    pass


@dataclass
class ToolResult:
    tool: str
    status: str
    content: dict
    duration_ms: float


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def seed_demo_data(db: Database) -> None:
    with db.session() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO accounts(id, name, plan, balance, email) VALUES "
            "('ACC-1001', 'ООО Ромашка', 'Team', 1250.50, 'billing@romashka.example')"
        )
        conn.execute(
            "INSERT OR IGNORE INTO accounts(id, name, plan, balance, email) VALUES "
            "('ACC-1002', 'ИП Васильев', 'Basic', 0.0, 'vasiliev@example.org')"
        )
        if conn.execute("SELECT COUNT(*) AS total FROM tickets").fetchone()["total"] == 0:
            conn.execute(
                "INSERT INTO tickets(id, account_id, subject, body, status, created_at) VALUES "
                "('T-1001', 'ACC-1001', 'Не приходят уведомления в Telegram', 'С 10 декабря не приходят уведомления.', 'open', '2026-12-10T09:15:00+00:00')"
            )
            conn.execute(
                "INSERT INTO tickets(id, account_id, subject, body, status, created_at) VALUES "
                "('T-1002', 'ACC-1001', 'Ошибка импорта CSV', 'Импорт падает с ошибкой кодировки.', 'closed', '2026-12-02T12:40:00+00:00')"
            )
            conn.execute(
                "INSERT INTO tickets(id, account_id, subject, body, status, created_at) VALUES "
                "('T-1003', 'ACC-1002', 'Вопрос по счёту', 'Когда формируется счёт на оплату?', 'open', '2026-12-12T08:05:00+00:00')"
            )


class ToolExecutor:
    def __init__(self, db: Database, timeout: float = 3.0, max_result_chars: int = 2400):
        self.db = db
        self.timeout = timeout
        self.max_result_chars = max_result_chars

    async def execute(self, name: str, arguments: dict, request_id: str) -> ToolResult:
        started = time.perf_counter()
        if name not in ARG_MODELS:
            result = ToolResult(name, "error", {"error": "unknown_tool"}, 0.0)
            self._audit(request_id, name, arguments, result.status, result.duration_ms)
            return result
        model = ARG_MODELS[name]
        try:
            args = model.model_validate(arguments)
        except ValidationError as exc:
            errors = [{"field": ".".join(str(part) for part in error["loc"]), "message": error["msg"]} for error in exc.errors()]
            duration = (time.perf_counter() - started) * 1000
            self._audit(request_id, name, arguments, "invalid", duration)
            return ToolResult(name, "invalid", {"error": "validation_error", "details": errors}, duration)

        if name == "create_ticket":
            result = self._propose_ticket(request_id, args)
        else:
            result = await self._execute_read_only(name, args, request_id)

        result.duration_ms = (time.perf_counter() - started) * 1000
        self._audit(request_id, name, args.model_dump(), result.status, result.duration_ms)
        result.content = self._fit_content(result.content)
        return result

    async def _execute_read_only(self, name: str, args: BaseModel, request_id: str) -> ToolResult:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                if name == "get_account":
                    payload = await asyncio.wait_for(asyncio.to_thread(self._get_account, args.account_id), timeout=self.timeout)
                else:
                    payload = await asyncio.wait_for(
                        asyncio.to_thread(self._list_tickets, args.account_id, args.limit), timeout=self.timeout
                    )
                if payload is None:
                    return ToolResult(name, "error", {"error": "account_not_found"}, 0.0)
                if isinstance(payload, dict) and payload.get("error"):
                    return ToolResult(name, "error", payload, 0.0)
                return ToolResult(name, "ok", payload, 0.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
                if attempt == 0:
                    await asyncio.sleep(0.02)
        return ToolResult(name, "error", {"error": "tool_failed", "message": str(last_error)}, 0.0)

    def _get_account(self, account_id: str) -> dict | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT id, name, plan, balance, email FROM accounts WHERE id = ?", (account_id,)
            ).fetchone()
        return dict(row) if row else None

    def _list_tickets(self, account_id: str, limit: int) -> list[dict] | None:
        with self.db.session() as conn:
            exists = conn.execute("SELECT 1 FROM accounts WHERE id = ?", (account_id,)).fetchone()
            if not exists:
                return None
            rows = conn.execute(
                "SELECT id, subject, status, created_at FROM tickets WHERE account_id = ? ORDER BY created_at DESC LIMIT ?",
                (account_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def _propose_ticket(self, request_id: str, args: CreateTicketArgs) -> ToolResult:
        with self.db.session() as conn:
            account = conn.execute("SELECT id FROM accounts WHERE id = ?", (args.account_id,)).fetchone()
            if not account:
                return ToolResult("create_ticket", "error", {"error": "account_not_found"}, 0.0)
            confirmation_id = "cnf_" + secrets.token_hex(8)
            conn.execute(
                "INSERT INTO confirmations(id, request_id, tool, args_json, status, created_at) VALUES (?, ?, ?, ?, 'pending', ?)",
                (confirmation_id, request_id, "create_ticket", args.model_dump_json(), _now_iso()),
            )
        return ToolResult(
            "create_ticket",
            "confirmation_required",
            {
                "confirmation_id": confirmation_id,
                "summary": "Создание заявки требует подтверждения пользователя.",
                "args": args.model_dump(),
            },
            0.0,
        )

    def _fit_content(self, content: dict) -> dict:
        serialized = json.dumps(content, ensure_ascii=False)
        if len(serialized) <= self.max_result_chars:
            return content
        return {"truncated": True, "preview": serialized[: self.max_result_chars]}

    def _audit(self, request_id: str, tool: str, args: dict, status: str, duration_ms: float) -> None:
        with self.db.session() as conn:
            conn.execute(
                "INSERT INTO tool_audit(request_id, tool, args_json, status, duration_ms, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (request_id, tool, json.dumps(args, ensure_ascii=False), status, duration_ms, _now_iso()),
            )

    def confirm(self, confirmation_id: str, idempotency_key: str) -> dict:
        if not idempotency_key or len(idempotency_key) > 100:
            raise ValueError("idempotency_key is required")
        with self.db.session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            confirmation = conn.execute("SELECT * FROM confirmations WHERE id = ?", (confirmation_id,)).fetchone()
            if not confirmation:
                raise ConfirmationNotFound(confirmation_id)
            if confirmation["status"] == "cancelled":
                raise ConfirmationConflict("confirmation_cancelled")
            if confirmation["status"] == "confirmed":
                ticket = conn.execute("SELECT * FROM tickets WHERE id = ?", (confirmation["ticket_id"],)).fetchone()
                return dict(ticket) | {"idempotent_replay": True}

            existing = conn.execute("SELECT * FROM tickets WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE confirmations SET status = 'confirmed', ticket_id = ?, decided_at = ? WHERE id = ?",
                    (existing["id"], _now_iso(), confirmation_id),
                )
                return dict(existing) | {"idempotent_replay": True}

            args = CreateTicketArgs.model_validate_json(confirmation["args_json"])
            ticket_id = "T-" + secrets.token_hex(3).upper()
            now = _now_iso()
            conn.execute(
                "INSERT INTO tickets(id, account_id, subject, body, status, idempotency_key, created_at) VALUES (?, ?, ?, ?, 'open', ?, ?)",
                (ticket_id, args.account_id, args.subject, args.body, idempotency_key, now),
            )
            conn.execute(
                "UPDATE confirmations SET status = 'confirmed', ticket_id = ?, decided_at = ? WHERE id = ?",
                (ticket_id, now, confirmation_id),
            )
            conn.execute(
                "INSERT INTO tool_audit(request_id, tool, args_json, status, duration_ms, created_at) VALUES (?, 'create_ticket:confirm', ?, 'confirmed', 0, ?)",
                (confirmation["request_id"], args.model_dump_json(), now),
            )
            ticket = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            return dict(ticket) | {"idempotent_replay": False}

    def cancel(self, confirmation_id: str) -> dict:
        with self.db.session() as conn:
            confirmation = conn.execute("SELECT * FROM confirmations WHERE id = ?", (confirmation_id,)).fetchone()
            if not confirmation:
                raise ConfirmationNotFound(confirmation_id)
            if confirmation["status"] == "confirmed":
                raise ConfirmationConflict("already_confirmed")
            if confirmation["status"] == "pending":
                conn.execute(
                    "UPDATE confirmations SET status = 'cancelled', decided_at = ? WHERE id = ?",
                    (_now_iso(), confirmation_id),
                )
            return {"id": confirmation_id, "status": "cancelled"}
