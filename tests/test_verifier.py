"""M4 acceptance test: deliberately corrupted inputs (wrong cell, wrong scale)
trigger abstention rather than a confident wrong answer.
"""
from __future__ import annotations

from datetime import date

from src.ingest.models import Cell
from src.sandbox.executor import SandboxResult
from src.verify.verifier import verify


def _cell(cell_id, label, value, unit="usd", decimals=-6, balance="credit", concept="us-gaap_Test") -> Cell:
    return Cell(
        cell_id=cell_id,
        ticker="AAPL",
        accession_no="acc1",
        statement="income_statement",
        concept=concept,
        label=label,
        period_type="duration",
        period_start=date(2024, 1, 1),
        period_end=date(2024, 12, 31),
        fiscal_year=2024,
        value=value,
        unit=unit,
        decimals=decimals,
        balance=balance,
    )


def test_confirmed_when_everything_checks_out():
    revenue = _cell("c1", "Net sales", 400_000_000_000.0)
    result = SandboxResult(success=True, answer=400_000_000_000.0, accessed_cell_ids=frozenset({"c1"}), error=None)

    verification = verify("What was Apple's net sales?", result, {"c1": revenue})

    assert verification.status == "confirmed"
    assert all(verification.checks.values())


def test_abstains_on_execution_failure():
    result = SandboxResult(success=False, answer=None, accessed_cell_ids=frozenset(), error="KeyError: 'x'")

    verification = verify("What was Apple's net sales?", result, {})

    assert verification.status == "abstain"
    assert "execution failed" in verification.reasons[0]


def test_abstains_when_accessed_cell_is_irrelevant_to_question():
    """The 'wrong cell' corruption case: program used a cell with no connection to the question."""
    treasury_stock = _cell("c1", "Treasury stock", 56_000_000_000.0, concept="us-gaap_TreasuryStockValue")
    result = SandboxResult(success=True, answer=56_000_000_000.0, accessed_cell_ids=frozenset({"c1"}), error=None)

    verification = verify("What was Apple's research and development expense?", result, {"c1": treasury_stock})

    assert verification.status == "abstain"
    assert verification.checks["cells_relevant_to_question"] is False


def test_abstains_when_cells_have_inconsistent_scale():
    """The 'wrong scale' corruption case: cells reported at different XBRL precision combined directly."""
    revenue_millions = _cell("c1", "Net sales", 400_000.0, decimals=-3)  # reported to nearest thousand
    revenue_raw = _cell("c2", "Net sales", 400_000_000_000.0, decimals=-6)  # reported to nearest million
    result = SandboxResult(success=True, answer=400_400_000.0, accessed_cell_ids=frozenset({"c1", "c2"}), error=None)

    verification = verify("What was the combined net sales figure?", result, {"c1": revenue_millions, "c2": revenue_raw})

    assert verification.status == "abstain"
    assert verification.checks["scale_consistent"] is False


def test_abstains_when_cells_have_inconsistent_units():
    usd_cell = _cell("c1", "Net sales", 400_000_000_000.0, unit="usd")
    other_cell = _cell("c2", "Net sales", 400_000_000.0, unit="eur")
    result = SandboxResult(success=True, answer=400_400_000_000.0, accessed_cell_ids=frozenset({"c1", "c2"}), error=None)

    verification = verify("What was net sales?", result, {"c1": usd_cell, "c2": other_cell})

    assert verification.status == "abstain"
    assert verification.checks["units_consistent"] is False


def test_abstains_when_answer_magnitude_is_implausible():
    revenue = _cell("c1", "Net sales", 400_000_000_000.0)
    # An answer 1000x larger than any input it was supposedly derived from.
    result = SandboxResult(success=True, answer=400_000_000_000_000.0, accessed_cell_ids=frozenset({"c1"}), error=None)

    verification = verify("What was Apple's net sales?", result, {"c1": revenue})

    assert verification.status == "abstain"
    assert verification.checks["magnitude_plausible"] is False


def test_abstains_when_program_referenced_unknown_cell():
    result = SandboxResult(success=True, answer=1.0, accessed_cell_ids=frozenset({"fabricated_id"}), error=None)

    verification = verify("What was Apple's net sales?", result, {})

    assert verification.status == "abstain"
    assert verification.checks["cells_known"] is False
