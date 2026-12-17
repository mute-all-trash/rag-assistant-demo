from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.docs_gen import generate_corpus, write_eval_set  # noqa: E402


def main() -> None:
    docs_count = generate_corpus(BACKEND_DIR / "data" / "docs")
    eval_count = write_eval_set(BACKEND_DIR / "evals" / "questions.json")
    print(f"generated {docs_count} documents and {eval_count} eval questions")


if __name__ == "__main__":
    main()
