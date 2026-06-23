"""High-level retrieval: embed -> FAISS top-N -> cross-encoder rerank -> top-k."""
from __future__ import annotations

from src.ingest.models import FilingDocument
from src.store.documents import IndexDoc, filing_to_index_docs
from src.store.embedder import Embedder
from src.store.index import VectorIndex
from src.store.reranker import Reranker


class Retriever:
    """Hybrid retrieval over two separate indices (cells, narrative text).

    A single shared index would let MD&A text — there are far more text chunks
    than cells — crowd cell candidates out of the top-N before the reranker
    ever sees them. Each source gets its own candidate pool so a numeric fact
    always has a chance, then the pools are merged and reranked together.
    """

    def __init__(self, embedder: Embedder | None = None, reranker: Reranker | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.reranker = reranker or Reranker()
        self.cell_index = VectorIndex(self.embedder)
        self.text_index = VectorIndex(self.embedder)

    def index_filings(self, filings: list[FilingDocument]) -> None:
        cell_docs: list[IndexDoc] = []
        text_docs: list[IndexDoc] = []
        for filing in filings:
            for doc in filing_to_index_docs(filing):
                (cell_docs if doc.kind == "cell" else text_docs).append(doc)
        self.cell_index.build(cell_docs)
        self.text_index.build(text_docs)

    def retrieve(self, question: str, k: int = 5, candidate_pool: int = 20) -> list[tuple[IndexDoc, float]]:
        candidates = self.cell_index.search(question, k=candidate_pool) + self.text_index.search(question, k=candidate_pool)
        reranked = self.reranker.rerank(question, candidates)
        return reranked[:k]
