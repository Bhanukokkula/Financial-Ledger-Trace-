"""Parser tests against real, cached SEC filings (no network calls in CI).

Fixtures were produced once via src.ingest.edgar_client + src.ingest.parser
against live EDGAR data and committed to data/cache/filings/.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.ingest.models import FilingDocument

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "filings"


def load_parsed(ticker: str, accession_no: str) -> FilingDocument | None:
    path = FIXTURES_DIR / ticker / f"{accession_no}.json"
    if not path.exists():
        return None
    return FilingDocument.from_dict(json.loads(path.read_text()))


def _cell(doc, **predicates):
    for c in doc.cells:
        if all(getattr(c, k) == v for k, v in predicates.items()):
            return c
    return None


def test_aapl_revenue_cell_has_correct_value_unit_and_period():
    doc = load_parsed("AAPL", "0000320193-25-000079")
    assert doc is not None, "AAPL fixture missing — run the fixture fetch script"

    cell = _cell(
        doc,
        statement="income_statement",
        concept="us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
        label="Net sales",
        fiscal_year=2025,
    )
    assert cell is not None
    assert cell.value == 416_161_000_000.0
    assert cell.unit == "usd"
    assert cell.period_type == "duration"
    assert str(cell.period_end) == "2025-09-27"
    assert cell.balance == "credit"


def test_aapl_cell_ids_are_unique_within_filing():
    doc = load_parsed("AAPL", "0000320193-25-000079")
    ids = [c.cell_id for c in doc.cells]
    assert len(ids) == len(set(ids))


def test_aapl_segment_breakdown_distinct_from_total():
    """Total net sales and the Products segment share a concept+period — must not collide."""
    doc = load_parsed("AAPL", "0000320193-25-000079")
    total = _cell(doc, statement="income_statement", label="Net sales", fiscal_year=2025)
    products = _cell(doc, statement="income_statement", label="Products", fiscal_year=2025)
    assert total is not None and products is not None
    assert total.cell_id != products.cell_id
    assert total.value != products.value
    assert products.segment_label is not None


def test_ko_fixture_loads_with_expected_revenue():
    doc = load_parsed("KO", "0001628280-26-010047")
    assert doc is not None, "KO fixture missing — run the fixture fetch script"

    cell = _cell(doc, statement="income_statement", concept="us-gaap_Revenues", fiscal_year=2025)
    assert cell is not None
    assert cell.value == 47_941_000_000.0
    assert cell.decimals == -6  # reported to the nearest million — a real scale quirk to track


def test_ko_treasury_stock_sign_convention_is_captured():
    """Treasury stock is a contra-equity account: stored as a positive magnitude but
    its 'debit' balance (in a section that is normally credit-balance) is the signal
    a verifier needs to apply the correct sign when it's used in a calculation."""
    doc = load_parsed("KO", "0001628280-26-010047")
    cell = _cell(doc, statement="balance_sheet", concept="us-gaap_TreasuryStockValue", fiscal_year=2025)
    assert cell is not None
    assert cell.value > 0
    assert cell.balance == "debit"


def test_filing_metadata_present():
    doc = load_parsed("AAPL", "0000320193-25-000079")
    assert doc.ticker == "AAPL"
    assert doc.form == "10-K"
    assert doc.period_of_report == "2025-09-27"
    assert len(doc.text_chunks) >= 1
    assert any(tc.section == "management_discussion" for tc in doc.text_chunks)


def test_get_cell_by_id_round_trips():
    doc = load_parsed("AAPL", "0000320193-25-000079")
    target = doc.cells[0]
    assert doc.get_cell(target.cell_id) is target
