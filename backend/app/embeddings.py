from __future__ import annotations

import hashlib
import logging
import os
import re
from array import array

logger = logging.getLogger(__name__)

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")

STOPWORDS = {
    "и", "в", "во", "на", "по", "для", "из", "с", "со", "до", "у", "о", "об", "от", "к", "ко",
    "ли", "же", "бы", "не", "ни", "а", "но", "или", "что", "как", "какой", "какая", "какое",
    "какие", "каких", "сколько", "когда", "где", "кто", "почему", "зачем", "какова", "каков",
    "какой", "это", "этот", "эта", "эти", "есть", "является", "можно", "нужно", "чем", "чего",
    "кому", "кем", "при", "про", "через", "после", "перед", "над", "под", "без", "также",
}


def content_tokens(text: str) -> list[str]:
    tokens = [match.group(0).lower() for match in WORD_RE.finditer(text)]
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def stem_token(token: str) -> str:
    return token[:5]


class HashEmbedder:
    """Детерминированный fallback для тестов и машин без fastembed."""

    backend = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = "hash-v1"

    def _features(self, text: str) -> list[str]:
        features: list[str] = []
        for token in content_tokens(text):
            features.append("w:" + stem_token(token))
            if len(token) >= 4:
                padded = f"^{token}$"
                for index in range(len(padded) - 3):
                    features.append("c:" + padded[index : index + 4])
        return features

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dim
            sign = 1.0 if (value >> 63) == 0 else -1.0
            vector[index] += sign
        norm = sum(component * component for component in vector) ** 0.5
        if norm > 0:
            vector = [component / norm for component in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class FastEmbedEmbedder:
    backend = "fastembed"

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir) if cache_dir else TextEmbedding(model_name=model_name)
        self._uses_prefixes = "e5" in model_name.lower()
        sample = next(iter(self._model.embed(["проверка"])))
        self.dim = len(sample)

    def _prefix(self, text: str, kind: str) -> str:
        if not self._uses_prefixes:
            return text
        return ("query: " if kind == "query" else "passage: ") + text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._prefix(text, "passage") for text in texts]
        return [list(map(float, vector)) for vector in self._model.embed(prepared)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, next(iter(self._model.embed([self._prefix(text, "query")])))))


def create_embedder(backend: str, model_name: str):
    if backend == "hash":
        return HashEmbedder()
    cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
    try:
        return FastEmbedEmbedder(model_name, cache_dir=cache_dir)
    except Exception as exc:
        if backend == "fastembed":
            raise
        logger.warning("fastembed unavailable (%s), using HashEmbedder", exc)
        return HashEmbedder()


def pack_vector(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def unpack_vector(blob: bytes) -> array:
    values = array("f")
    values.frombytes(blob)
    return values
