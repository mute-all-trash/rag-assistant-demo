from __future__ import annotations

from app.config import ContextBudget
from app.context import build_context
from app.retrieval import SearchHit
from app.tools import TOOL_SCHEMAS
from app.tokens import estimate_tokens


def make_hit(index: int) -> SearchHit:
    return SearchHit(
        chunk_id=index,
        doc_id=f"doc{index}",
        anchor=f"anchor{index}",
        title=f"Документ {index}",
        heading=f"Раздел {index}",
        text="полезный текст " * 400,
        score=0.9,
        rrf_score=0.1,
    )


def test_budget_limits_sections_and_history():
    budget = ContextBudget(
        system=50,
        tools=10,
        recent_history=40,
        history_messages=4,
        summary=15,
        rag_total=60,
        rag_chunks=5,
        rag_chunk=30,
        answer_reserve=100,
    )
    history = [
        {"role": "user", "content": "старый вопрос " * 50},
        {"role": "assistant", "content": "старый ответ " * 50},
        {"role": "user", "content": "новый вопрос " * 20},
        {"role": "assistant", "content": "новый ответ"},
        {"role": "user", "content": "последний вопрос"},
    ]
    hits = [make_hit(index) for index in range(8)]
    bundle = build_context("Текущий вопрос?", history, "сводка " * 100, hits, TOOL_SCHEMAS, budget)

    assert bundle.messages[0]["role"] == "system"
    assert bundle.messages[-1] == {"role": "user", "content": "Текущий вопрос?"}
    assert bundle.usage["system"] <= budget.system
    assert bundle.usage["summary"] <= budget.summary
    assert bundle.usage["history"] <= budget.recent_history
    assert bundle.usage["rag"] <= budget.rag_total
    assert len(bundle.citations) <= budget.rag_chunks
    assert bundle.usage["answer_reserve"] == 100
    history_messages = bundle.messages[2:-1]
    assert len(history_messages) <= budget.history_messages
    assert all(estimate_tokens(message["content"]) <= budget.recent_history for message in history_messages)


def test_no_hits_marks_context_empty():
    budget = ContextBudget()
    bundle = build_context("вопрос", [], None, [], TOOL_SCHEMAS, budget)
    assert bundle.citations == []
    assert "ничего не найдено" in bundle.messages[0]["content"]
    assert bundle.messages[-1]["role"] == "user"
