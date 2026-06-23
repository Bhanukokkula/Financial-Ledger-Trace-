"""Regression coverage for cell_to_text: locks in that benchmark cells (which
carry placeholder date/fiscal_year/unit metadata, since FinQA's plain-text
tables don't have real XBRL dates or units) don't have that placeholder
metadata rendered as if it were real — found during the M5 fairness audit.
"""
from __future__ import annotations

from datetime import date

from src.ingest.models import Cell
from src.store.documents import cell_to_text


def _benchmark_cell(value: float) -> Cell:
    return Cell(
        cell_id="ex1|row3|col1",
        ticker="ex1",
        accession_no="ex1",
        statement="benchmark_table",
        concept="finqa_table_cell",
        label="american express (payments volume ( billions ))",
        period_type="instant",
        period_start=None,
        period_end=date(2000, 1, 1),  # placeholder — must not leak into the rendered text
        fiscal_year=0,  # placeholder — must not leak into the rendered text
        value=value,
        unit="usd",  # placeholder — must not leak into the rendered text
        decimals=None,
        balance=None,
    )


def _real_edgar_cell() -> Cell:
    return Cell(
        cell_id="AAPL|acc1|income_statement|concept|p1",
        ticker="AAPL",
        accession_no="acc1",
        statement="income_statement",
        concept="us-gaap_Revenues",
        label="Net sales",
        period_type="duration",
        period_start=date(2024, 9, 29),
        period_end=date(2025, 9, 27),
        fiscal_year=2025,
        value=416_161_000_000.0,
        unit="usd",
        decimals=-6,
        balance="credit",
    )


def test_benchmark_cell_text_omits_placeholder_date_and_unit():
    text = cell_to_text(_benchmark_cell(637.0), company_name="ignored")
    assert "2000-01-01" not in text
    assert "fiscal year 0" not in text
    assert "usd" not in text
    assert "637" in text
    assert "american express" in text


def test_benchmark_cell_text_formats_decimal_values_without_scientific_notation():
    text = cell_to_text(_benchmark_cell(0.935), company_name="ignored")
    assert "0.935" in text
    assert "e+" not in text and "e-" not in text


def test_benchmark_cell_text_formats_large_values_without_scientific_notation():
    text = cell_to_text(_benchmark_cell(416_161_000_000.0), company_name="ignored")
    assert "416,161,000,000" in text
    assert "e+" not in text


def test_real_edgar_cell_text_still_includes_real_period_and_unit():
    """The fix is scoped to benchmark cells only — real EDGAR cells must keep
    their (real, trustworthy) period and unit metadata in the rendered text."""
    text = cell_to_text(_real_edgar_cell(), company_name="Apple Inc.")
    assert "2025" in text
    assert "usd" in text
    assert "416,161,000,000" in text
