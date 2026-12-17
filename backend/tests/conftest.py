from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.docs_gen import generate_corpus


@pytest.fixture
def settings(tmp_path):
    cfg = Settings(
        db_path=tmp_path / "app.db",
        docs_dir=tmp_path / "docs",
        static_dir=tmp_path / "static",
    )
    cfg.embed_backend = "hash"
    cfg.rerank_backend = "lexical"
    cfg.rerank_threshold = 0.35
    cfg.first_token_timeout = 0.5
    cfg.total_timeout = 3.0
    cfg.breaker_failures = 3
    cfg.breaker_recovery_seconds = 60.0
    cfg.limits.rate_burst = 1000
    cfg.limits.rate_per_second = 1000.0
    cfg.limits.daily_budget = 10000
    cfg.limits.concurrency = 3
    cfg.limits.queue_max_size = 5
    cfg.limits.queue_timeout_seconds = 0.5
    cfg.limits.heartbeat_seconds = 10.0
    generate_corpus(cfg.docs_dir)
    return cfg
