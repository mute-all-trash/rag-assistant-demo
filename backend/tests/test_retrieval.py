from __future__ import annotations

import json

import pytest

from app.db import Database
from app.docs_gen import build_eval_set
from app.embeddings import HashEmbedder
from app.retrieval import Retriever, LexicalReranker, build_index, split_section_body


def build_retriever(settings, threshold: float | None = None):
    db = Database(settings.db_path)
    embedder = HashEmbedder()
    reranker = LexicalReranker(threshold if threshold is not None else settings.rerank_threshold)
    count = build_index(db, settings.docs_dir, embedder)
    retriever = Retriever(db, embedder, reranker, settings.rerank_candidates, settings.budget.rag_chunks)
    return retriever, db, count


def test_index_builds_chunks_and_vector_table(settings):
    retriever, db, count = build_retriever(settings)
    assert count == 40
    assert db.vector_enabled
    hits = retriever.search("Сколько заявок в месяц входит в тариф Team?")
    assert hits
    assert hits[0].doc_id == "tariffs"
    assert hits[0].anchor == "tariff-plans"


def test_eval_set_size():
    questions = build_eval_set()["questions"]
    assert len(questions) == 50


def test_eval_set_retrieval_quality(settings):
    retriever, _db, _count = build_retriever(settings)
    data = build_eval_set()["questions"]
    failures = []
    for item in data:
        hits = retriever.search(item["question"])
        if item["expect_refusal"]:
            if hits:
                failures.append({"id": item["id"], "got": [(h.doc_id, h.anchor, round(h.score, 3)) for h in hits[:3]]})
        else:
            if not any(hit.doc_id == item["expected_doc_id"] and hit.anchor == item["expected_anchor"] for hit in hits):
                failures.append({"id": item["id"], "got": [(h.doc_id, h.anchor, round(h.score, 3)) for h in hits[:3]]})
    assert not failures, json.dumps(failures, ensure_ascii=False, indent=2)


def test_threshold_filters_low_scores(settings):
    retriever, _db, _count = build_retriever(settings, threshold=0.99)
    assert retriever.search("Сколько заявок в месяц входит в тариф Team?") == []


def test_long_section_is_split_with_overlap():
    paragraph = "слово " * 100
    body = "\n\n".join(f"{index} {paragraph}" for index in range(20))
    pieces = split_section_body(body, max_chars=600, overlap_ratio=0.2)
    assert len(pieces) > 1
    assert all(len(piece) <= 900 for piece in pieces)


def test_retriever_rejects_dimension_mismatch(settings):
    retriever, _db, _count = build_retriever(settings)
    retriever.embedder = HashEmbedder(dim=128)
    with pytest.raises(RuntimeError):
        retriever.search("тариф")
