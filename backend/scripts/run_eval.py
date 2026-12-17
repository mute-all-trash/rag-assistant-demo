from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.docs_gen import write_eval_set  # noqa: E402
from app.embeddings import create_embedder  # noqa: E402
from app.retrieval import Retriever, create_reranker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--eval-file", type=Path, default=BACKEND_DIR / "evals" / "questions.json")
    args = parser.parse_args()

    if not args.eval_file.exists():
        write_eval_set(args.eval_file)
    data = json.loads(args.eval_file.read_text(encoding="utf-8"))
    questions = data["questions"]

    settings = Settings.from_env()
    db = Database(settings.db_path)
    embedder = create_embedder(settings.embed_backend, settings.embedding_model)
    reranker = create_reranker(settings.rerank_backend, settings.rerank_model, settings.rerank_threshold)
    retriever = Retriever(
        db,
        embedder,
        reranker,
        rerank_candidates=settings.rerank_candidates,
        top_k=settings.budget.rag_chunks,
    )

    answerable_total = 0
    answerable_hits = 0
    refusal_total = 0
    refusal_correct = 0
    failures: list[dict] = []
    for item in questions:
        hits = retriever.search(item["question"])
        if item["expect_refusal"]:
            refusal_total += 1
            if not hits:
                refusal_correct += 1
            else:
                failures.append({"id": item["id"], "question": item["question"], "got": [(h.doc_id, h.anchor, round(h.score, 3)) for h in hits[:3]]})
        else:
            answerable_total += 1
            matched = any(hit.doc_id == item["expected_doc_id"] and hit.anchor == item["expected_anchor"] for hit in hits)
            if matched:
                answerable_hits += 1
            else:
                failures.append({"id": item["id"], "question": item["question"], "got": [(h.doc_id, h.anchor, round(h.score, 3)) for h in hits[:3]]})

    report = {
        "embedder": f"{embedder.backend}:{embedder.model_name}",
        "reranker": "lexical" if not hasattr(reranker, "score_many") else "cross-encoder",
        "total_questions": len(questions),
        "answerable_total": answerable_total,
        "hit_at_5": round(answerable_hits / answerable_total, 4) if answerable_total else 0.0,
        "refusal_total": refusal_total,
        "refusal_accuracy": round(refusal_correct / refusal_total, 4) if refusal_total else 0.0,
        "failures": failures,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
