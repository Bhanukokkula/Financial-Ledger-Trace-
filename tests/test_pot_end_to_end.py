"""M3 acceptance test: end-to-end on sample questions, a generated program
runs in the sandbox and returns a numeric answer. Requires a live LLM call
(skipped without GEMINI_API_KEY) since the point is to prove the real
generation -> sandbox path works, not a mocked one.
"""
from __future__ import annotations

import os

import pytest

from src.config import settings
from src.providers.factory import get_provider
from src.reasoning.generator import ProgramGenerator
from src.sandbox.executor import execute_program
from src.store.retriever import Retriever
from tests.test_ingest import load_parsed

pytestmark = pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="requires GEMINI_API_KEY")


@pytest.fixture(scope="module")
def retriever():
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    r = Retriever()
    r.index_filings([aapl])
    return r


@pytest.fixture(scope="module")
def generator():
    return ProgramGenerator(get_provider(settings))


def test_simple_lookup_question_end_to_end(retriever, generator):
    question = "What were Apple's net sales in fiscal year 2025, in dollars?"
    candidates = retriever.retrieve(question, k=5)
    code = generator.generate(question, candidates)

    cells = {doc.ref_id: _cell_value(doc.ref_id) for doc, _ in candidates if doc.kind == "cell"}

    result = execute_program(code, cells)
    assert result.success, f"program failed: {result.error}\ncode:\n{code}"
    assert result.answer == pytest.approx(416_161_000_000.0, rel=1e-6)
    assert len(result.accessed_cell_ids) >= 1


def test_yoy_change_question_end_to_end(retriever, generator):
    question = "What was the year-over-year dollar change in Apple's net sales from fiscal 2024 to fiscal 2025?"
    candidates = retriever.retrieve(question, k=8)
    code = generator.generate(question, candidates)

    cells = {doc.ref_id: _cell_value(doc.ref_id) for doc, _ in candidates if doc.kind == "cell"}

    result = execute_program(code, cells)
    assert result.success, f"program failed: {result.error}\ncode:\n{code}"
    assert result.answer == pytest.approx(416_161_000_000.0 - 391_035_000_000.0, rel=1e-3)


def _cell_value(cell_id: str) -> float:
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    return aapl.get_cell(cell_id).value
