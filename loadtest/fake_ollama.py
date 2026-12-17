from __future__ import annotations

import asyncio
import json
import os
import random

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="fake ollama for load tests")

FIRST_DELAY = float(os.getenv("FAKE_FIRST_TOKEN_DELAY", "0.25"))
TOKEN_DELAY = float(os.getenv("FAKE_TOKEN_DELAY", "0.02"))
TOKENS = int(os.getenv("FAKE_TOKENS", "12"))
ERROR_RATE = float(os.getenv("FAKE_ERROR_RATE", "0"))
ERROR_MODE = os.getenv("FAKE_ERROR_MODE", "http")
RNG = random.Random(int(os.getenv("FAKE_SEED", "42")))
WORDS = ["Фрагмент ", "ответа ", "по ", "документации ", "[tariffs#tariff-plans]."]

stats = {"requests": 0, "active": 0, "errors": 0, "max_active": 0}


def _should_fail() -> bool:
    return ERROR_RATE > 0 and RNG.random() < ERROR_RATE


@app.get("/stats")
def get_stats() -> dict:
    return stats


@app.post("/api/chat")
async def chat(request: Request):
    payload = await request.json()
    model = payload.get("model", "fake")
    stats["requests"] += 1

    if payload.get("stream") is False:
        await asyncio.sleep(FIRST_DELAY)
        return {"model": model, "message": {"role": "assistant", "content": "Краткая сводка."}, "done": True}

    if _should_fail():
        stats["errors"] += 1
        if ERROR_MODE == "http":
            return JSONResponse(status_code=500, content={"error": "fake failure"})
        if ERROR_MODE == "midstream":
            async def broken():
                yield json.dumps({"message": {"role": "assistant", "content": "Начало "}, "done": False}, ensure_ascii=False) + "\n"
                await asyncio.sleep(TOKEN_DELAY)
                raise RuntimeError("fake midstream failure")

            return StreamingResponse(broken(), media_type="application/x-ndjson")

    messages = payload.get("messages") or []
    user_messages = [item.get("content", "") for item in messages if item.get("role") == "user"]
    last_user = user_messages[-1].lower() if user_messages else ""
    last_role = messages[-1].get("role") if messages else None
    if "создай заявку" in last_user and payload.get("tools"):
        async def tool_turn():
            if last_role == "tool":
                chunks = [
                    {"role": "assistant", "content": "Заявка предложена. "},
                    {"role": "assistant", "content": "Подтвердите создание в карточке ниже [roles#roles-matrix]."},
                ]
            else:
                chunks = [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "create_ticket",
                                    "arguments": {
                                        "account_id": "ACC-1001",
                                        "subject": "Заявка из чата",
                                        "body": "Проверка подтверждения из интерфейса.",
                                    },
                                }
                            }
                        ],
                    }
                ]
            yield json.dumps({"model": model, "message": chunks[0], "done": False}, ensure_ascii=False) + "\n"
            await asyncio.sleep(TOKEN_DELAY)
            if len(chunks) > 1:
                yield json.dumps({"model": model, "message": chunks[1], "done": False}, ensure_ascii=False) + "\n"
                await asyncio.sleep(TOKEN_DELAY)
            yield json.dumps({"model": model, "message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False) + "\n"

        return StreamingResponse(tool_turn(), media_type="application/x-ndjson")

    async def generate():
        stats["active"] += 1
        stats["max_active"] = max(stats["max_active"], stats["active"])
        try:
            await asyncio.sleep(FIRST_DELAY)
            if await request.is_disconnected():
                return
            for index in range(TOKENS):
                if await request.is_disconnected():
                    return
                line = {
                    "model": model,
                    "message": {"role": "assistant", "content": WORDS[index % len(WORDS)]},
                    "done": False,
                }
                yield json.dumps(line, ensure_ascii=False) + "\n"
                await asyncio.sleep(TOKEN_DELAY)
            yield json.dumps({"model": model, "message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False) + "\n"
        finally:
            stats["active"] -= 1

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("FAKE_OLLAMA_PORT", "11434")), log_level="warning")
