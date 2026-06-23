"""Structured representation of a parsed filing.

A Cell is the atomic, citable unit the rest of the system reasons over: one
reported number, with enough metadata (period, unit, scale, sign convention)
to verify a computation that uses it. cell_id is deterministic so the same
fact always resolves to the same ID across re-parses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from datetime import date


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _parse_period_key(period_key: str) -> tuple[str, date | None, date]:
    """Parse edgartools period keys: 'instant_YYYY-MM-DD' or 'duration_START_END'."""
    if period_key.startswith("instant_"):
        d = date.fromisoformat(period_key.removeprefix("instant_"))
        return "instant", None, d
    if period_key.startswith("duration_"):
        start_s, end_s = period_key.removeprefix("duration_").split("_")
        return "duration", date.fromisoformat(start_s), date.fromisoformat(end_s)
    raise ValueError(f"Unrecognized period key format: {period_key!r}")


@dataclass(frozen=True)
class Cell:
    cell_id: str
    ticker: str
    accession_no: str
    statement: str  # "income_statement" | "balance_sheet" | "cash_flow_statement"
    concept: str  # XBRL tag, e.g. "us-gaap_Revenues"
    label: str  # human-readable row label, e.g. "Net sales"
    period_type: str  # "instant" | "duration"
    period_start: date | None
    period_end: date
    fiscal_year: int
    value: float
    unit: str  # e.g. "usd"
    decimals: int | None  # XBRL precision indicator, e.g. -6 == rounded to nearest 1e6
    balance: str | None  # "debit" | "credit" | None — sign convention of the underlying concept
    segment_label: str | None = None  # e.g. "srt:ProductOrServiceAxis: Products" for segment/geo breakdowns

    @staticmethod
    def build(
        *,
        ticker: str,
        accession_no: str,
        statement: str,
        concept: str,
        label: str,
        period_key: str,
        value: float,
        unit: str,
        decimals: int | None,
        balance: str | None,
        segment_label: str | None = None,
    ) -> "Cell":
        period_type, period_start, period_end = _parse_period_key(period_key)
        # concept+period alone isn't always unique: segment/geo breakdown rows share a
        # concept+period with the total, cash flow statements reuse the same instant fact
        # for both "beginning balance" and "ending balance" rows, and a note disclosure can
        # restate a balance-sheet line under the same label with a different (rounded)
        # value. Label plus segment disambiguates all of these.
        seg_suffix = f"|{_slug(segment_label)}" if segment_label else ""
        cell_id = f"{ticker}|{accession_no}|{statement}|{concept}|{period_key}|{_slug(label)}{seg_suffix}"
        return Cell(
            cell_id=cell_id,
            ticker=ticker,
            accession_no=accession_no,
            statement=statement,
            concept=concept,
            label=label,
            period_type=period_type,
            period_start=period_start,
            period_end=period_end,
            fiscal_year=period_end.year,
            value=value,
            unit=unit,
            decimals=decimals,
            balance=balance,
            segment_label=segment_label,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["period_start"] = self.period_start.isoformat() if self.period_start else None
        d["period_end"] = self.period_end.isoformat()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Cell":
        d = dict(d)
        d["period_start"] = date.fromisoformat(d["period_start"]) if d["period_start"] else None
        d["period_end"] = date.fromisoformat(d["period_end"])
        return Cell(**d)


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    ticker: str
    accession_no: str
    section: str  # e.g. "management_discussion", "risk_factors"
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "TextChunk":
        return TextChunk(**d)


@dataclass(frozen=True)
class FilingDocument:
    ticker: str
    company_name: str
    accession_no: str
    form: str
    filing_date: str
    period_of_report: str
    cells: list[Cell] = field(default_factory=list)
    text_chunks: list[TextChunk] = field(default_factory=list)

    def get_cell(self, cell_id: str) -> Cell:
        for cell in self.cells:
            if cell.cell_id == cell_id:
                return cell
        raise KeyError(f"No cell with id {cell_id!r}")

    def find_cells(
        self,
        *,
        concept: str | None = None,
        label: str | None = None,
        fiscal_year: int | None = None,
        statement: str | None = None,
    ) -> list[Cell]:
        """Programmatic line-item lookup, e.g. find_cells(label="Net sales", fiscal_year=2023)."""
        results = self.cells
        if concept is not None:
            results = [c for c in results if c.concept == concept]
        if label is not None:
            results = [c for c in results if c.label == label]
        if fiscal_year is not None:
            results = [c for c in results if c.fiscal_year == fiscal_year]
        if statement is not None:
            results = [c for c in results if c.statement == statement]
        return results

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "accession_no": self.accession_no,
            "form": self.form,
            "filing_date": self.filing_date,
            "period_of_report": self.period_of_report,
            "cells": [c.to_dict() for c in self.cells],
            "text_chunks": [t.to_dict() for t in self.text_chunks],
        }

    @staticmethod
    def from_dict(d: dict) -> "FilingDocument":
        return FilingDocument(
            ticker=d["ticker"],
            company_name=d["company_name"],
            accession_no=d["accession_no"],
            form=d["form"],
            filing_date=d["filing_date"],
            period_of_report=d["period_of_report"],
            cells=[Cell.from_dict(c) for c in d["cells"]],
            text_chunks=[TextChunk.from_dict(t) for t in d["text_chunks"]],
        )
