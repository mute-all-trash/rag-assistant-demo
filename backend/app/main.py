from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .db import Database
from .docs_gen import generate_corpus
from .embeddings import create_embedder
from .limits import RequestQueue, TokenBucketLimiter
from .llm import CircuitBreaker, OllamaClient, ResilientLLM
from .retrieval import Retriever, build_index, create_reranker
from .service import AdmissionError, ChatService
from .tools import ConfirmationConflict, ConfirmationNotFound, ToolExecutor, seed_demo_data

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    message: str = Field(min_length=1, max_length=4000)


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")


def ensure_index(db: Database, settings: Settings, embedder) -> int:
    chunk_count = int(db.scalar("SELECT COUNT(*) FROM chunks") or 0)
    docs_exist = settings.docs_dir.exists() and any(settings.docs_dir.glob("*.md"))
    if chunk_count == 0:
        if not docs_exist:
            generate_corpus(settings.docs_dir)
        return build_index(db, settings.docs_dir, embedder)
    row = db.scalar("SELECT value FROM meta WHERE key = 'embedding_dim'")
    if row is not None and int(row) != getattr(embedder, "dim", int(row)):
        raise RuntimeError(
            "Индекс построен другой моделью эмбеддингов. Удалите базу или пересоберите индекс."
        )
    return chunk_count


def create_app(
    settings: Settings | None = None,
    llm_client=None,
    embedder=None,
    reranker=None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.db_path)
    seed_demo_data(db)
    embedder = embedder or create_embedder(settings.embed_backend, settings.embedding_model)
    reranker = reranker or create_reranker(settings.rerank_backend, settings.rerank_model, settings.rerank_threshold)
    ensure_index(db, settings, embedder)

    retriever = Retriever(
        db,
        embedder,
        reranker,
        rerank_candidates=settings.rerank_candidates,
        top_k=settings.budget.rag_chunks,
    )
    llm_client = llm_client or OllamaClient(
        settings.ollama_url,
        num_ctx=settings.budget.num_ctx,
    )
    breaker = CircuitBreaker(settings.breaker_failures, settings.breaker_recovery_seconds)
    llm = ResilientLLM(
        llm_client,
        primary_model=settings.primary_model,
        fallback_model=settings.fallback_model,
        breaker=breaker,
        first_token_timeout=settings.first_token_timeout,
        total_timeout=settings.total_timeout,
    )
    tools = ToolExecutor(db, timeout=settings.tool_timeout)
    limiter = TokenBucketLimiter(settings.limits.rate_burst, settings.limits.rate_per_second)
    queue = RequestQueue(settings.limits.concurrency, settings.limits.queue_max_size, settings.limits.queue_timeout_seconds)
    service = ChatService(settings, db, retriever, llm, tools, limiter, queue)

    app = FastAPI(title="Полка AI assistant demo", version="0.1.0")
    app.state.settings = settings
    app.state.db = db
    app.state.service = service
    app.state.tools = tools
    app.state.retriever = retriever
    app.state.embedder = embedder
    app.state.llm_client = llm_client

    @app.middleware("http")
    async def normalize_absolute_target(request: Request, call_next):
        # Некоторые reverse proxy и браузерные модули присылают absolute-form request target.
        raw_path = request.scope.get("path", "")
        candidate = raw_path[1:] if raw_path.startswith("/") and raw_path[1:6] == "http:" else raw_path
        if candidate.startswith(("http://", "https://")):
            parsed = urlsplit(candidate)
            request.scope["path"] = parsed.path or "/"
            request.scope["raw_path"] = (parsed.path or "/").encode("utf-8")
            if parsed.query:
                request.scope["query_string"] = parsed.query.encode("utf-8")
        return await call_next(request)

    @app.get("/api/health")
    def health() -> dict:
        chunks = int(db.scalar("SELECT COUNT(*) FROM chunks") or 0)
        return {
            "status": "ok",
            "chunks": chunks,
            "embedder": embedder.backend,
            "embedder_model": embedder.model_name,
            "llm_backend": getattr(llm_client, "backend", "unknown"),
            "primary_model": settings.primary_model,
            "fallback_model": settings.fallback_model,
            "vector_search": db.vector_enabled,
        }

    def _client_ip(request: Request) -> str:
        if settings.trust_proxy:
            forwarded = request.headers.get("x-forwarded-for")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _error_response(error: AdmissionError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content={"error": error.code, "message": error.message},
            headers={"Retry-After": str(error.retry_after)},
        )

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request):
        stored = service.get_stored_answer(payload.request_id, payload.session_id)
        if stored:
            return StreamingResponse(
                service.replay(payload.request_id, stored),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
            )
        ip = _client_ip(request)
        admission_error = service.admit(ip, payload.session_id)
        if admission_error:
            return _error_response(admission_error)
        ticket = service.enqueue()
        if ticket is None:
            return _error_response(
                AdmissionError(429, "queue_full", "Очередь запросов переполнена. Повторите позже.", 2)
            )
        service.register_request(payload.request_id, payload.session_id, ip)
        return StreamingResponse(
            service.stream(payload.request_id, payload.session_id, payload.message, ticket),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.get("/api/requests/{request_id}")
    def get_request(request_id: str, session_id: str):
        stored = service.get_stored_answer(request_id, session_id)
        if not stored:
            return JSONResponse(status_code=404, content={"error": "not_found"})
        return {"request_id": request_id, **stored}

    @app.post("/api/confirmations/{confirmation_id}/confirm")
    def confirm(confirmation_id: str, payload: ConfirmRequest):
        try:
            ticket = tools.confirm(confirmation_id, payload.idempotency_key)
        except ConfirmationNotFound:
            return JSONResponse(status_code=404, content={"error": "confirmation_not_found"})
        except ConfirmationConflict as exc:
            return JSONResponse(status_code=409, content={"error": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})
        return {"ticket": ticket}

    @app.post("/api/confirmations/{confirmation_id}/cancel")
    def cancel(confirmation_id: str):
        try:
            result = tools.cancel(confirmation_id)
        except ConfirmationNotFound:
            return JSONResponse(status_code=404, content={"error": "confirmation_not_found"})
        except ConfirmationConflict as exc:
            return JSONResponse(status_code=409, content={"error": str(exc)})
        return result

    static_dir = Path(settings.static_dir)
    if static_dir.exists() and (static_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:create_app", factory=True, host="0.0.0.0", port=8000)
