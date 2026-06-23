"""M2 acceptance test: for hand-written questions, the correct source cell
appears in top-k retrieval. Builds a real index over the AAPL/KO fixtures and
measures + reports hit@k (no network calls — sentence-transformers/cross-encoder
models are loaded from the local HF cache populated on first run).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.store.retriever import Retriever
from tests.test_ingest import load_parsed

RESULTS_PATH = Path(__file__).parent.parent / "eval" / "results" / "m2_retrieval.json"

# (question, lookup predicates for the gold cell)
GOLD_QUESTIONS = [
    ("What were Apple's net sales in fiscal year 2025?", dict(ticker="AAPL", statement="income_statement", label="Net sales", fiscal_year=2025)),
    ("What was Apple's cost of sales in fiscal year 2024?", dict(ticker="AAPL", statement="income_statement", label="Cost of sales", fiscal_year=2024)),
    ("How much research and development expense did Apple report for FY2025?", dict(ticker="AAPL", statement="income_statement", label="Research and development", fiscal_year=2025)),
    ("What was Apple's total operating income in fiscal 2023?", dict(ticker="AAPL", statement="income_statement", label="Operating income", fiscal_year=2023)),
    ("What was Apple's net income for fiscal year 2024?", dict(ticker="AAPL", statement="income_statement", label="Net income", fiscal_year=2024)),
    ("What was Coca-Cola's net operating revenue in fiscal year 2025?", dict(ticker="KO", statement="income_statement", concept="us-gaap_Revenues", fiscal_year=2025)),
    ("What was Coca-Cola's total assets at the end of fiscal 2025?", dict(ticker="KO", statement="balance_sheet", concept="us-gaap_Assets", fiscal_year=2025)),
    ("How much treasury stock did Coca-Cola hold in fiscal year 2025?", dict(ticker="KO", statement="balance_sheet", concept="us-gaap_TreasuryStockValue", fiscal_year=2025)),
    ("What was Coca-Cola's inventories balance in fiscal 2024?", dict(ticker="KO", statement="balance_sheet", concept="us-gaap_InventoryNet", fiscal_year=2024)),
    ("What was Apple's cash and cash equivalents at the end of fiscal 2025?", dict(ticker="AAPL", statement="balance_sheet", concept="us-gaap_CashAndCashEquivalentsAtCarryingValue", fiscal_year=2025)),
]

K = 5


@pytest.fixture(scope="module")
def retriever():
    aapl = load_parsed("AAPL", "0000320193-25-000079")
    ko = load_parsed("KO", "0001628280-26-010047")
    r = Retriever()
    r.index_filings([aapl, ko])
    return r


@pytest.fixture(scope="module")
def filings():
    return {
        "AAPL": load_parsed("AAPL", "0000320193-25-000079"),
        "KO": load_parsed("KO", "0001628280-26-010047"),
    }


def _gold_cell_id(filings, predicates: dict) -> str:
    ticker = predicates.pop("ticker")
    doc = filings[ticker]
    matches = doc.find_cells(**predicates)
    assert len(matches) >= 1, f"No gold cell found for {ticker} {predicates}"
    return matches[0].cell_id


def test_retrieval_hit_rate_at_k(retriever, filings):
    hits = 0
    per_question = []
    for question, predicates in GOLD_QUESTIONS:
        gold_id = _gold_cell_id(filings, dict(predicates))
        results = retriever.retrieve(question, k=K)
        retrieved_ids = [doc.ref_id for doc, _ in results]
        hit = gold_id in retrieved_ids
        hits += int(hit)
        per_question.append({"question": question, "gold_cell_id": gold_id, "hit": hit, "retrieved": retrieved_ids})

    hit_rate = hits / len(GOLD_QUESTIONS)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"k": K, "hit_rate": hit_rate, "questions": per_question}, indent=2))

    print(f"\nRetrieval hit@{K}: {hits}/{len(GOLD_QUESTIONS)} = {hit_rate:.0%}")
    assert hit_rate >= 0.8, f"hit@{K} too low: {hit_rate:.0%} (see {RESULTS_PATH})"
