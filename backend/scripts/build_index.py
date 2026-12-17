from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.embeddings import create_embedder  # noqa: E402
from app.retrieval import build_index  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    db = Database(settings.db_path)
    embedder = create_embedder(settings.embed_backend, settings.embedding_model)
    count = build_index(db, settings.docs_dir, embedder)
    print(f"indexed {count} chunks with {embedder.backend}:{embedder.model_name} into {settings.db_path}")


if __name__ == "__main__":
    main()
