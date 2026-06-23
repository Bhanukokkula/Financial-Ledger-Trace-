"""Cross-encoder reranker — rescoes a small candidate set for query-document relevance."""
from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.store.documents import IndexDoc

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = _load_model(model_name)

    def rerank(self, query: str, candidates: list[tuple[IndexDoc, float]]) -> list[tuple[IndexDoc, float]]:
        if not candidates:
            return []
        pairs = [(query, doc.text) for doc, _ in candidates]
        scores = self._model.predict(pairs)
        reranked = sorted(zip([doc for doc, _ in candidates], scores), key=lambda x: x[1], reverse=True)
        return [(doc, float(score)) for doc, score in reranked]
