"""M4 acceptance test: the graph runs end-to-end (retrieve -> generate ->
execute -> verify), and deliberately corrupted state causes abstention. The
full LangGraph run needs a live LLM call (skipped without GEMINI_API_KEY);
the corruption cases are tested directly against the execute/verify nodes
since they don't depend on what the model generates.
"""
from __future__ import annotations

import os

import pytest

from src.config import settings
from src.graph.pipeline import build_cell_lookup, build_graph
from src.providers.factory import get_provider
from src.reasoning.generator import ProgramGenerator
from src.sandbox.executor import execute_program
from src.store.retriever import Retriever
from src.verify.verifier import verify
from tests.test_ingest import load_parsed


def test_corrupted_code_referencing_wrong_cell_triggers_abstention():
    """Bypasses generation: feeds the execute+verify nodes a program that
    deliberately uses an irrelevant cell, proving the pipeline abstains
    instead of returning a confident wrong answer."""
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    cell_lookup = build_cell_lookup([aapl])

    treasury_like_cell = next(c for c in aapl.cells if c.concept == "us-gaap_CommercialPaper")
    code = f"answer = cells['{treasury_like_cell.cell_id}']"
    cells = {treasury_like_cell.cell_id: treasury_like_cell.value}

    sandbox_result = execute_program(code, cells)
    assert sandbox_result.success  # the program itself runs fine — it's just wrong

    verification = verify("What was Apple's research and development expense?", sandbox_result, cell_lookup)
    assert verification.status == "abstain"


def test_corrupted_code_mixing_scales_triggers_abstention():
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    cell_lookup = build_cell_lookup([aapl])

    net_sales = next(c for c in aapl.cells if c.label == "Net sales" and c.fiscal_year == 2025)
    # Same concept, deliberately mislabeled metadata to simulate a different reporting scale.
    import dataclasses

    corrupted = dataclasses.replace(net_sales, cell_id="corrupted_scale_cell", decimals=-3, value=net_sales.value / 1000)
    cell_lookup[corrupted.cell_id] = corrupted

    code = f"answer = cells['{net_sales.cell_id}'] + cells['{corrupted.cell_id}']"
    cells = {net_sales.cell_id: net_sales.value, corrupted.cell_id: corrupted.value}

    sandbox_result = execute_program(code, cells)
    assert sandbox_result.success

    verification = verify("What was Apple's net sales?", sandbox_result, cell_lookup)
    assert verification.status == "abstain"
    assert verification.checks["scale_consistent"] is False


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="requires GEMINI_API_KEY")
def test_full_graph_confirms_a_correct_answer_end_to_end():
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    cell_lookup = build_cell_lookup([aapl])
    retriever = Retriever()
    retriever.index_filings([aapl])
    generator = ProgramGenerator(get_provider(settings))

    graph = build_graph(retriever, generator, cell_lookup)
    final_state = graph.invoke({"question": "What were Apple's net sales in fiscal year 2025?", "k": 5})

    assert final_state["status"] == "confirmed"
    assert final_state["final_answer"] == pytest.approx(416_161_000_000.0, rel=1e-6)
