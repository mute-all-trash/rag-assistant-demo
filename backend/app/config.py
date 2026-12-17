from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


@dataclass
class ContextBudget:
    system: int = 400
    tools: int = 700
    recent_history: int = 1500
    history_messages: int = 4
    summary: int = 400
    rag_total: int = 2500
    rag_chunks: int = 5
    rag_chunk: int = 500
    answer_reserve: int = 1024
    num_ctx: int = 8192


@dataclass
class LimitSettings:
    rate_burst: int = 120
    rate_per_second: float = 0.5
    daily_budget: int = 2000
    concurrency: int = 3
    queue_max_size: int = 50
    queue_timeout_seconds: float = 20.0
    heartbeat_seconds: float = 15.0


@dataclass
class Settings:
    db_path: Path = BASE_DIR / "data" / "app.db"
    docs_dir: Path = BASE_DIR / "data" / "docs"
    static_dir: Path = BASE_DIR / "static"
    ollama_url: str = "http://localhost:11434"
    primary_model: str = "qwen2.5:3b"
    fallback_model: str = "qwen2.5:1.5b"
    embed_backend: str = "auto"
    embedding_model: str = "intfloat/multilingual-e5-small"
    rerank_backend: str = "auto"
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_threshold: float = 0.35
    rerank_candidates: int = 20
    first_token_timeout: float = 8.0
    total_timeout: float = 90.0
    breaker_failures: int = 3
    breaker_recovery_seconds: float = 60.0
    max_agent_steps: int = 4
    tool_timeout: float = 3.0
    trust_proxy: bool = False
    limits: LimitSettings = field(default_factory=LimitSettings)
    budget: ContextBudget = field(default_factory=ContextBudget)

    @classmethod
    def from_env(cls) -> "Settings":
        limits = LimitSettings(
            rate_burst=_env_int("RATE_BURST", 120),
            rate_per_second=_env_float("RATE_PER_SECOND", 0.5),
            daily_budget=_env_int("DAILY_BUDGET", 2000),
            concurrency=_env_int("MAX_CONCURRENT_LLM", 3),
            queue_max_size=_env_int("QUEUE_MAX_SIZE", 50),
            queue_timeout_seconds=_env_float("QUEUE_TIMEOUT_SECONDS", 20.0),
            heartbeat_seconds=_env_float("HEARTBEAT_SECONDS", 15.0),
        )
        return cls(
            db_path=Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "app.db"))),
            docs_dir=Path(os.getenv("DOCS_DIR", str(BASE_DIR / "data" / "docs"))),
            static_dir=Path(os.getenv("STATIC_DIR", str(BASE_DIR / "static"))),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            primary_model=os.getenv("PRIMARY_MODEL", "qwen2.5:3b"),
            fallback_model=os.getenv("FALLBACK_MODEL", "qwen2.5:1.5b"),
            embed_backend=os.getenv("EMBED_BACKEND", "auto"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
            rerank_backend=os.getenv("RERANK_BACKEND", "auto"),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
            rerank_threshold=_env_float("RERANK_THRESHOLD", 0.35),
            rerank_candidates=_env_int("RERANK_CANDIDATES", 20),
            first_token_timeout=_env_float("FIRST_TOKEN_TIMEOUT", 8.0),
            total_timeout=_env_float("TOTAL_TIMEOUT", 90.0),
            max_agent_steps=_env_int("MAX_AGENT_STEPS", 4),
            tool_timeout=_env_float("TOOL_TIMEOUT", 3.0),
            trust_proxy=os.getenv("TRUST_PROXY", "0") == "1",
            limits=limits,
        )
