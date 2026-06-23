"""FAISS-backed vector index over IndexDocs (cells + text chunks)."""
from __future__ import annotations

import faiss
import numpy as np

from src.store.documents import IndexDoc
from src.store.embedder import Embedder


class VectorIndex:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self._index: faiss.Index | None = None
        self._docs: list[IndexDoc] = []

    def build(self, docs: list[IndexDoc]) -> None:
        self._docs = list(docs)
        if not self._docs:
            self._index = None
            return
        embeddings = self.embedder.embed([d.text for d in self._docs])
        index = faiss.IndexFlatIP(self.embedder.dimension)  # cosine sim via normalized inner product
        index.add(embeddings)
        self._index = index

    def search(self, query: str, k: int = 5) -> list[tuple[IndexDoc, float]]:
        if self._index is None or not self._docs:
            return []
        query_vec = self.embedder.embed([query])
        k = min(k, len(self._docs))
        scores, indices = self._index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self._docs[idx], float(score)))
        return results
