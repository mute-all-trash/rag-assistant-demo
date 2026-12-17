from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

from .db import Database
from .embeddings import content_tokens, pack_vector, stem_token, unpack_vector

SECTION_RE = re.compile(r"^##\s+(.+?)\s+\{#([a-z0-9-]+)\}\s*$", re.MULTILINE)
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
CHUNK_MAX_CHARS = 1400
RRF_K = 60
CANDIDATE_LIMIT = 30


@dataclass
class SourceChunk:
    doc_id: str
    anchor: str
    title: str
    heading: str
    text: str


@dataclass
class SearchHit:
    chunk_id: int
    doc_id: str
    anchor: str
    title: str
    heading: str
    text: str
    score: float
    rrf_score: float


def parse_markdown(path: Path) -> tuple[str, list[tuple[str, str, str]]]:
    raw = path.read_text(encoding="utf-8")
    matches = list(SECTION_RE.finditer(raw))
    title_match = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    sections: list[tuple[str, str, str]] = []
    for index, match in enumerate(matches):
        heading = match.group(1).strip()
        anchor = match.group(2).strip()
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        body = raw[body_start:body_end].strip()
        sections.append((anchor, heading, body))
    return title, sections


def split_section_body(body: str, max_chars: int = CHUNK_MAX_CHARS, overlap_ratio: float = 0.2) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    paragraphs = [part.strip() for part in body.split("\n\n") if part.strip()]
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 2 > max_chars:
            pieces.append("\n\n".join(current))
            overlap_chars = int(max_chars * overlap_ratio)
            tail: list[str] = []
            tail_len = 0
            for previous in reversed(current):
                if tail_len + len(previous) > overlap_chars:
                    break
                tail.insert(0, previous)
                tail_len += len(previous)
            current = tail
            current_len = sum(len(item) + 2 for item in current)
        current.append(paragraph)
        current_len += len(paragraph) + 2
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def collect_chunks(docs_dir: Path) -> list[SourceChunk]:
    chunks: list[SourceChunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        title, sections = parse_markdown(path)
        doc_id = path.stem
        for anchor, heading, body in sections:
            for piece in split_section_body(body):
                chunks.append(
                    SourceChunk(
                        doc_id=doc_id,
                        anchor=anchor,
                        title=title,
                        heading=heading,
                        text=f"{heading}\n{piece}",
                    )
                )
    return chunks


def build_index(db: Database, docs_dir: Path, embedder) -> int:
    chunks = collect_chunks(docs_dir)
    if not chunks:
        raise ValueError(f"no markdown documents found in {docs_dir}")
    embed_inputs = [f"{chunk.title}. {chunk.text}" for chunk in chunks]
    vectors = embedder.embed_documents(embed_inputs)
    dim = len(vectors[0])
    with db.session() as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM chunks_fts")
        conn.execute("DROP TABLE IF EXISTS chunk_vec")
        if db.vector_enabled:
            conn.execute(f"CREATE VIRTUAL TABLE chunk_vec USING vec0(embedding float[{dim}])")
        for chunk, vector in zip(chunks, vectors):
            cursor = conn.execute(
                "INSERT INTO chunks(doc_id, anchor, title, heading, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                (chunk.doc_id, chunk.anchor, chunk.title, chunk.heading, chunk.text, pack_vector(vector)),
            )
            chunk_id = cursor.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(rowid, title, heading, text, doc_id, anchor) VALUES (?, ?, ?, ?, ?, ?)",
                (chunk_id, chunk.title, chunk.heading, chunk.text, chunk.doc_id, chunk.anchor),
            )
            if db.vector_enabled:
                conn.execute(
                    "INSERT INTO chunk_vec(rowid, embedding) VALUES (?, ?)",
                    (chunk_id, pack_vector(vector)),
                )
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_backend', ?)", (embedder.backend,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder_model', ?)", (embedder.model_name,))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)", (str(dim),))
    return len(chunks)


def _fts_query(query: str) -> str:
    tokens = content_tokens(query)
    if not tokens:
        tokens = [match.group(0).lower() for match in WORD_RE.finditer(query)]
    tokens = [token for token in tokens if token]
    if not tokens:
        return ""
    return " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"*' for token in tokens[:16])


class LexicalReranker:
    backend = "lexical"

    def __init__(self, threshold: float = 0.35):
        self.threshold = threshold

    def score(self, query: str, text: str) -> float:
        query_stems = {stem_token(token) for token in content_tokens(query)}
        if not query_stems:
            return 0.0
        text_stems = {stem_token(token) for token in content_tokens(text)}
        matched = len(query_stems & text_stems)
        return matched / len(query_stems)


class CrossEncoderReranker:
    backend = "cross-encoder"

    def __init__(self, model_name: str, threshold: float = 0.35):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)
        self.threshold = threshold
        self.model_name = model_name

    def score_many(self, query: str, texts: list[str]) -> list[float]:
        raw_scores = self._model.rerank(query, texts)
        scores: list[float] = []
        for item in raw_scores:
            value = float(getattr(item, "score", item))
            scores.append(1.0 / (1.0 + math.exp(-value)))
        return scores


def create_reranker(backend: str, model_name: str, threshold: float):
    if backend == "lexical":
        return LexicalReranker(threshold)
    try:
        return CrossEncoderReranker(model_name, threshold)
    except Exception as exc:
        if backend == "cross-encoder":
            raise
        logger.warning("cross-encoder reranker unavailable (%s), using LexicalReranker", exc)
        return LexicalReranker(threshold)


class Retriever:
    def __init__(self, db: Database, embedder, reranker, rerank_candidates: int = 20, top_k: int = 5):
        self.db = db
        self.embedder = embedder
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.top_k = top_k
        with db.session() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()
            self.index_dim = int(row["value"]) if row else None

    def _bm25(self, query: str) -> list[int]:
        match = _fts_query(query)
        if not match:
            return []
        sql = (
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts) LIMIT ?"
        )
        with self.db.session() as conn:
            try:
                rows = conn.execute(sql, (match, CANDIDATE_LIMIT)).fetchall()
            except Exception:
                tokens = [m.group(0).lower() for m in WORD_RE.finditer(query)][:16]
                exact = " OR ".join(f'"{token}"' for token in tokens if token)
                if not exact:
                    return []
                rows = conn.execute(sql, (exact, CANDIDATE_LIMIT)).fetchall()
        return [int(row["rowid"]) for row in rows]

    def _vector(self, query: str) -> list[int]:
        vector = self.embedder.embed_query(query)
        with self.db.session() as conn:
            if self.db.vector_enabled:
                try:
                    rows = conn.execute(
                        "SELECT rowid FROM chunk_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                        (pack_vector(vector), CANDIDATE_LIMIT),
                    ).fetchall()
                    return [int(row["rowid"]) for row in rows]
                except Exception:
                    pass
            rows = conn.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL").fetchall()
        if not rows:
            return []
        query_vector = np.asarray(vector, dtype=np.float32)
        scored: list[tuple[float, int]] = []
        for row in rows:
            candidate = np.frombuffer(row["embedding"], dtype=np.float32)
            if candidate.shape != query_vector.shape:
                continue
            denominator = float(np.linalg.norm(candidate) * np.linalg.norm(query_vector))
            similarity = float(np.dot(candidate, query_vector) / denominator) if denominator else 0.0
            scored.append((similarity, int(row["id"])))
        scored.sort(reverse=True)
        return [chunk_id for _, chunk_id in scored[:CANDIDATE_LIMIT]]

    def _rrf(self, lists: list[list[int]]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for ids in lists:
            for rank, chunk_id in enumerate(ids, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        return scores

    def _rerank(
        self, query: str, candidates: list[tuple[int, float]], texts: dict[int, str]
    ) -> list[tuple[float, int, float]]:
        if hasattr(self.reranker, "score_many"):
            raw_scores = self.reranker.score_many(query, [texts[chunk_id] for chunk_id, _ in candidates])
        else:
            raw_scores = [self.reranker.score(query, texts[chunk_id]) for chunk_id, _ in candidates]
        return [
            (score, chunk_id, rrf_score)
            for (chunk_id, rrf_score), score in zip(candidates, raw_scores)
        ]

    def search(self, query: str, top_k: int | None = None) -> list[SearchHit]:
        if not query.strip():
            return []
        if self.index_dim is not None and self.index_dim != getattr(self.embedder, "dim", self.index_dim):
            raise RuntimeError("embedding dimension mismatch; rebuild the index with the configured embedder")
        bm25_ids = self._bm25(query)
        vector_ids = self._vector(query)
        fused = self._rrf([bm25_ids, vector_ids])
        if not fused:
            return []
        fused_sorted = sorted(fused.items(), key=lambda item: item[1], reverse=True)[: self.rerank_candidates]
        ids = [chunk_id for chunk_id, _ in fused_sorted]
        placeholders = ",".join("?" for _ in ids)
        with self.db.session() as conn:
            rows = conn.execute(
                f"SELECT id, doc_id, anchor, title, heading, text FROM chunks WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        by_id = {int(row["id"]): row for row in rows}
        texts = {chunk_id: by_id[chunk_id]["text"] for chunk_id in ids if chunk_id in by_id}
        candidates = [(chunk_id, rrf_score) for chunk_id, rrf_score in fused_sorted if chunk_id in by_id]
        reranked = self._rerank(query, candidates, texts)
        threshold = getattr(self.reranker, "threshold", 0.35)
        accepted = [(score, chunk_id, rrf_score) for score, chunk_id, rrf_score in reranked if score >= threshold]
        accepted.sort(key=lambda item: item[0], reverse=True)
        limit = top_k or self.top_k
        hits: list[SearchHit] = []
        for score, chunk_id, rrf_score in accepted[:limit]:
            row = by_id[chunk_id]
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    doc_id=row["doc_id"],
                    anchor=row["anchor"],
                    title=row["title"],
                    heading=row["heading"],
                    text=row["text"],
                    score=float(score),
                    rrf_score=float(rrf_score),
                )
            )
        return hits
