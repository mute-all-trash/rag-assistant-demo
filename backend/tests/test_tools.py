from __future__ import annotations

import asyncio

import pytest

from app.db import Database
from app.tools import (
    ConfirmationConflict,
    ConfirmationNotFound,
    ToolExecutor,
    seed_demo_data,
)


@pytest.fixture
def executor(tmp_path):
    db = Database(tmp_path / "tools.db")
    seed_demo_data(db)
    return ToolExecutor(db, timeout=0.5)


async def test_get_account_ok_and_audit(executor):
    result = await executor.execute("get_account", {"account_id": "ACC-1001"}, "req-1")
    assert result.status == "ok"
    assert result.content["name"] == "ООО Ромашка"
    with executor.db.session() as conn:
        row = conn.execute("SELECT tool, status FROM tool_audit WHERE request_id = 'req-1'").fetchone()
    assert (row["tool"], row["status"]) == ("get_account", "ok")


async def test_validation_error_and_unknown_tool(executor):
    invalid = await executor.execute("get_account", {"account_id": "bad", "extra": 1}, "req-2")
    assert invalid.status == "invalid"
    assert invalid.content["error"] == "validation_error"
    assert {item["field"] for item in invalid.content["details"]} == {"account_id", "extra"}

    unknown = await executor.execute("drop_table", {}, "req-3")
    assert unknown.status == "error"
    assert unknown.content["error"] == "unknown_tool"


async def test_list_tickets_unknown_account(executor):
    result = await executor.execute("list_tickets", {"account_id": "ACC-9999"}, "req-4")
    assert result.status == "error"
    assert result.content["error"] == "account_not_found"


async def test_read_only_tool_retries_once(executor, monkeypatch):
    calls = {"count": 0}
    original = executor._get_account

    def flaky(account_id: str):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("transient failure")
        return original(account_id)

    monkeypatch.setattr(executor, "_get_account", flaky)
    result = await executor.execute("get_account", {"account_id": "ACC-1001"}, "req-5")
    assert result.status == "ok"
    assert calls["count"] == 2


async def test_tool_timeout_returns_error(executor, monkeypatch):
    def slow(_account_id: str):
        import time

        time.sleep(0.3)
        return None

    executor.timeout = 0.03
    monkeypatch.setattr(executor, "_get_account", slow)
    result = await executor.execute("get_account", {"account_id": "ACC-1001"}, "req-6")
    assert result.status == "error"
    assert result.content["error"] == "tool_failed"


async def test_create_ticket_requires_confirmation_and_is_idempotent(executor):
    with executor.db.session() as conn:
        before = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    proposed = await executor.execute(
        "create_ticket",
        {"account_id": "ACC-1001", "subject": "Тестовая заявка", "body": "Описание проблемы"},
        "req-7",
    )
    assert proposed.status == "confirmation_required"
    confirmation_id = proposed.content["confirmation_id"]
    with executor.db.session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == before

    ticket = executor.confirm(confirmation_id, "key-1")
    assert ticket["status"] == "open"
    assert ticket["account_id"] == "ACC-1001"
    assert ticket["idempotent_replay"] is False

    replay = executor.confirm(confirmation_id, "key-1")
    assert replay["id"] == ticket["id"]
    assert replay["idempotent_replay"] is True

    second = await executor.execute(
        "create_ticket",
        {"account_id": "ACC-1001", "subject": "Другая заявка", "body": "Другое описание"},
        "req-8",
    )
    reused = executor.confirm(second.content["confirmation_id"], "key-1")
    assert reused["id"] == ticket["id"]
    with executor.db.session() as conn:
        rows = conn.execute("SELECT COUNT(*) FROM tickets WHERE idempotency_key = 'key-1'").fetchone()[0]
        assert rows == 1
        audit = conn.execute("SELECT status FROM tool_audit WHERE tool = 'create_ticket:confirm'").fetchone()
        assert audit["status"] == "confirmed"


async def test_cancel_confirmation_and_conflicts(executor):
    proposed = await executor.execute(
        "create_ticket",
        {"account_id": "ACC-1001", "subject": "Отмена", "body": "Проверка отмены"},
        "req-9",
    )
    confirmation_id = proposed.content["confirmation_id"]
    assert executor.cancel(confirmation_id)["status"] == "cancelled"
    with pytest.raises(ConfirmationConflict):
        executor.confirm(confirmation_id, "key-2")
    assert executor.cancel(confirmation_id)["status"] == "cancelled"
    with pytest.raises(ConfirmationNotFound):
        executor.confirm("missing", "key-3")
