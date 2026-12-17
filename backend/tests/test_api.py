from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from app.llm import StubLLM
from app.main import create_app
from app.service import ChatService


def parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


def make_client(settings, turns=None):
    stub = StubLLM(turns or [])
    app = create_app(settings, llm_client=stub)
    return TestClient(app), stub, app


def chat(client: TestClient, message: str, request_id: str = "req-1", session_id: str = "sess-1"):
    with client.stream(
        "POST",
        "/api/chat",
        json={"request_id": request_id, "session_id": session_id, "message": message},
    ) as response:
        return response.status_code, "".join(response.iter_text())


def test_health(settings):
    client, _stub, _app = make_client(settings)
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] == 40
    assert body["embedder"] == "hash"
    assert body["llm_backend"] == "stub"
    assert body["vector_search"] is True


def test_chat_streams_tokens_citations_and_done(settings):
    turns = [{"tokens": ["На тарифе Team ", "доступно 3000 заявок в месяц ", "[tariffs#tariff-plans]."]}]
    client, stub, _app = make_client(settings, turns)
    status, body = chat(client, "Сколько заявок в месяц входит в тариф Team?")
    assert status == 200
    events = parse_sse(body)
    types = [event["type"] for event in events]
    assert types[0] == "queue"
    assert "citation" in types
    assert "token" in types
    assert types[-1] == "done"
    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert "3000 заявок" in text
    done = events[-1]
    assert done["status"] == "completed"
    assert done["fallback"] is False
    assert done["citations"][0]["doc_id"] == "tariffs"

    stored = client.get("/api/requests/req-1", params={"session_id": "sess-1"}).json()
    assert stored["answer"] == text
    assert len(stub.chat_calls) == 1


def test_replay_same_request_id_does_not_call_model_again(settings):
    turns = [{"tokens": ["Ответ про тариф Team."]}]
    client, stub, _app = make_client(settings, turns)
    status, body = chat(client, "Сколько заявок в месяц входит в тариф Team?")
    assert status == 200
    status, replay_body = chat(client, "Сколько заявок в месяц входит в тариф Team?")
    assert status == 200
    events = parse_sse(replay_body)
    assert events[-1]["replayed"] is True
    assert len(stub.chat_calls) == 1
    status, other_session = chat(client, "другой вопрос", request_id="req-1", session_id="sess-2")
    assert status == 200
    assert "replayed" not in parse_sse(other_session)[-1]
    assert len(stub.chat_calls) == 2


def test_rate_limit_returns_429_with_retry_after(settings):
    settings.limits.rate_burst = 1
    settings.limits.rate_per_second = 0.01
    client, stub, _app = make_client(settings, [{"tokens": ["первый"]}, {"tokens": ["второй"]}])
    status, _body = chat(client, "вопрос", request_id="r1")
    assert status == 200
    response = client.post("/api/chat", json={"request_id": "r2", "session_id": "sess-1", "message": "вопрос"})
    assert response.status_code == 429
    assert response.json()["error"] == "rate_limited"
    assert "retry-after" in response.headers
    assert int(response.headers["retry-after"]) >= 1


def test_daily_budget_returns_429(settings):
    settings.limits.daily_budget = 1
    client, _stub, _app = make_client(settings, [{"tokens": ["первый"]}, {"tokens": ["второй"]}])
    status, _body = chat(client, "вопрос", request_id="r1")
    assert status == 200
    response = client.post("/api/chat", json={"request_id": "r2", "session_id": "sess-1", "message": "вопрос"})
    assert response.status_code == 429
    assert response.json()["error"] == "daily_budget_exceeded"
    assert int(response.headers["retry-after"]) >= 1


def test_queue_full_returns_429(settings):
    settings.limits.queue_max_size = 0
    settings.limits.concurrency = 1
    client, _stub, app = make_client(settings)
    blocker = app.state.service.queue.enqueue()
    try:
        response = client.post("/api/chat", json={"request_id": "r1", "session_id": "sess-1", "message": "вопрос"})
    finally:
        blocker.release()
    assert response.status_code == 429
    assert response.json()["error"] == "queue_full"


def test_tool_call_flow_and_audit(settings):
    turns = [
        {"tool_calls": [{"id": "c1", "name": "get_account", "arguments": {"account_id": "ACC-1001"}}]},
        {"tokens": ["Аккаунт ООО Ромашка на тарифе Team."]},
    ]
    client, stub, app = make_client(settings, turns)
    status, body = chat(client, "Покажи данные аккаунта ACC-1001")
    assert status == 200
    events = parse_sse(body)
    types = [event["type"] for event in events]
    assert "tool_start" in types and "tool_result" in types
    result = next(event for event in events if event["type"] == "tool_result")
    assert result["status"] == "ok"
    assert result["content"]["name"] == "ООО Ромашка"
    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert "ООО Ромашка" in text
    assert events[-1]["status"] == "completed"
    assert len(stub.chat_calls) == 2
    tool_messages = [message for message in stub.chat_calls[1]["messages"] if message["role"] == "tool"]
    assert len(tool_messages) == 1
    assert "ООО Ромашка" in tool_messages[0]["content"]
    with app.state.db.session() as conn:
        audit = conn.execute("SELECT tool, status FROM tool_audit WHERE request_id = 'req-1'").fetchall()
    assert [(row["tool"], row["status"]) for row in audit] == [("get_account", "ok")]


def test_create_ticket_confirmation_flow(settings):
    turns = [
        {
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "create_ticket",
                    "arguments": {"account_id": "ACC-1001", "subject": "Проблема с почтой", "body": "Письма не приходят"},
                }
            ]
        },
        {"tokens": ["Подтвердите создание заявки в интерфейсе."]},
    ]
    client, _stub, app = make_client(settings, turns)
    status, body = chat(client, "Создай заявку для ACC-1001 про почту")
    assert status == 200
    events = parse_sse(body)
    result = next(event for event in events if event["type"] == "tool_result")
    assert result["status"] == "confirmation_required"
    confirmation_id = result["content"]["confirmation_id"]
    with app.state.db.session() as conn:
        before = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    response = client.post(
        f"/api/confirmations/{confirmation_id}/confirm",
        json={"idempotency_key": "confirm-key-1"},
    )
    assert response.status_code == 200
    ticket = response.json()["ticket"]
    assert ticket["subject"] == "Проблема с почтой"
    assert ticket["idempotent_replay"] is False

    replay = client.post(
        f"/api/confirmations/{confirmation_id}/confirm",
        json={"idempotency_key": "confirm-key-1"},
    )
    assert replay.status_code == 200
    assert replay.json()["ticket"]["id"] == ticket["id"]
    assert replay.json()["ticket"]["idempotent_replay"] is True

    with app.state.db.session() as conn:
        after = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    assert after == before + 1

    assert client.post("/api/confirmations/missing/confirm", json={"idempotency_key": "k"}).status_code == 404
    assert client.post(f"/api/confirmations/{confirmation_id}/cancel").status_code == 409


def test_fallback_to_extractive_answer_when_all_models_down(settings):
    client, stub, _app = make_client(settings, [{"error": "down"}, {"error": "down"}])
    status, body = chat(client, "Сколько заявок в месяц входит в тариф Team?")
    assert status == 200
    events = parse_sse(body)
    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert "Выжимка" in text or "выжимка" in text
    assert "tariffs#tariff-plans" in text
    done = events[-1]
    assert done["status"] == "fallback"
    assert done["fallback"] is True
    assert [call["model"] for call in stub.chat_calls] == ["qwen2.5:3b", "qwen2.5:1.5b"]


def test_fallback_without_hits_reports_honestly(settings):
    client, _stub, _app = make_client(settings, [{"error": "down"}, {"error": "down"}])
    status, body = chat(client, "Есть ли приложение для Apple Watch?")
    assert status == 200
    events = parse_sse(body)
    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert "недоступна" in text
    assert events[-1]["status"] == "fallback"


def test_step_limit(settings):
    settings.max_agent_steps = 1
    turns = [{"tool_calls": [{"id": "c1", "name": "get_account", "arguments": {"account_id": "ACC-1001"}}]}]
    client, _stub, _app = make_client(settings, turns)
    status, body = chat(client, "Покажи аккаунт ACC-1001")
    assert status == 200
    events = parse_sse(body)
    text = "".join(event["text"] for event in events if event["type"] == "token")
    assert "лимит шагов" in text
    assert events[-1]["status"] == "step_limit"


def test_forwarded_for_is_ignored_unless_proxy_trusted(settings):
    settings.limits.rate_burst = 1
    settings.limits.rate_per_second = 0.01
    client, _stub, _app = make_client(settings, [{"tokens": ["первый"]}, {"tokens": ["второй"]}])
    first = client.post(
        "/api/chat",
        json={"request_id": "f1", "session_id": "sess-f", "message": "вопрос"},
        headers={"X-Forwarded-For": "203.0.113.10"},
    )
    assert first.status_code == 200
    second = client.post(
        "/api/chat",
        json={"request_id": "f2", "session_id": "sess-f", "message": "вопрос"},
        headers={"X-Forwarded-For": "203.0.113.11"},
    )
    assert second.status_code == 429


def test_validation_errors(settings):
    client, _stub, _app = make_client(settings)
    bad = client.post("/api/chat", json={"request_id": "bad id!", "session_id": "sess-1", "message": "привет"})
    assert bad.status_code == 422
    empty = client.post("/api/chat", json={"request_id": "r1", "session_id": "sess-1", "message": ""})
    assert empty.status_code == 422
    extra = client.post("/api/chat", json={"request_id": "r1", "session_id": "sess-1", "message": "x", "admin": True})
    assert extra.status_code == 422
    assert client.get("/api/requests/missing", params={"session_id": "sess-1"}).status_code == 404


async def test_queue_timeout_emits_error_event(settings):
    settings.limits.concurrency = 1
    settings.limits.queue_max_size = 2
    settings.limits.queue_timeout_seconds = 0.05
    settings.limits.heartbeat_seconds = 10.0
    stub = StubLLM([])
    app = create_app(settings, llm_client=stub)
    service: ChatService = app.state.service
    blocker = service.queue.enqueue()
    ticket = service.queue.enqueue()
    assert ticket.position == 1
    chunks = [chunk async for chunk in service.stream("req-q", "sess-q", "вопрос", ticket)]
    events = parse_sse("".join(chunks))
    assert events[0]["type"] == "queue"
    assert events[0]["position"] == 1
    error = next(event for event in events if event["type"] == "error")
    assert error["code"] == "queue_timeout"
    assert events[-1]["type"] == "done"
    assert events[-1]["status"] == "queue_timeout"
    assert len(stub.chat_calls) == 0
    assert service.queue.active == 1
    blocker.release()
    assert service.queue.active == 0


async def test_heartbeat_during_slow_model(settings):
    settings.limits.heartbeat_seconds = 0.03
    stub = StubLLM([{"tokens": [], "hang_after": 0.12}])
    app = create_app(settings, llm_client=stub)
    service: ChatService = app.state.service
    ticket = service.queue.enqueue()
    chunks = [chunk async for chunk in service.stream("req-hb", "sess-hb", "тариф Team", ticket)]
    events = parse_sse("".join(chunks))
    assert any(event["type"] == "heartbeat" for event in events)
    assert events[-1]["type"] == "done"
    assert service.queue.active == 0


async def test_client_abort_releases_queue_slot(settings):
    settings.limits.concurrency = 1
    settings.limits.heartbeat_seconds = 0.02
    stub = StubLLM([{"tokens": ["начало"], "hang_after": 0.3}])
    app = create_app(settings, llm_client=stub)
    service: ChatService = app.state.service
    ticket = service.queue.enqueue()
    stream: AsyncIterator[str] = service.stream("req-abort", "sess-abort", "вопрос", ticket)
    received = []
    async for chunk in stream:
        received.append(chunk)
        if '"type": "token"' in chunk:
            break
    await stream.aclose()
    assert service.queue.active == 0
    assert any("token" in chunk for chunk in received)
