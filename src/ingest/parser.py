"""Parse an edgartools TenK/TenQ object into a FilingDocument of Cells + TextChunks."""
from __future__ import annotations

from src.ingest.models import Cell, FilingDocument, TextChunk

_STATEMENT_ATTRS = {
    "income_statement": "income_statement",
    "balance_sheet": "balance_sheet",
    "cash_flow_statement": "cash_flow_statement",
}

_TEXT_SECTIONS = ["management_discussion", "risk_factors"]


def _parse_statement(statement_obj, statement_name: str, ticker: str, accession_no: str) -> list[Cell]:
    cells: list[Cell] = []
    for row in statement_obj.get_raw_data():
        if not row.get("has_values"):
            continue
        concept = row["concept"]
        label = row["label"]
        balance = row.get("balance")
        segment_label = row.get("full_dimension_label")
        for period_key, value in row["values"].items():
            if not isinstance(value, (int, float)):
                continue  # some concepts carry non-numeric (text/string) facts
            unit = row.get("units", {}).get(period_key, "usd")
            decimals = row.get("decimals", {}).get(period_key)
            cells.append(
                Cell.build(
                    ticker=ticker,
                    accession_no=accession_no,
                    statement=statement_name,
                    concept=concept,
                    label=label,
                    period_key=period_key,
                    value=float(value),
                    unit=unit,
                    decimals=decimals,
                    balance=balance,
                    segment_label=segment_label,
                )
            )
    return cells


def parse_filing(
    filing_obj, ticker: str, accession_no: str, form: str, filing_date: str, company_name: str
) -> FilingDocument:
    """filing_obj is the edgartools TenK/TenQ object (e.g. from Filing.obj())."""
    cells: list[Cell] = []
    for statement_name, attr in _STATEMENT_ATTRS.items():
        statement_obj = getattr(filing_obj, attr)
        cells.extend(_parse_statement(statement_obj, statement_name, ticker, accession_no))

    text_chunks: list[TextChunk] = []
    for section in _TEXT_SECTIONS:
        text = getattr(filing_obj, section, None)
        if not text or not isinstance(text, str):
            continue
        chunk_id = f"{ticker}|{accession_no}|{section}"
        text_chunks.append(TextChunk(chunk_id=chunk_id, ticker=ticker, accession_no=accession_no, section=section, text=text))

    period_of_report = str(filing_obj.period_of_report)

    return FilingDocument(
        ticker=ticker,
        company_name=company_name,
        accession_no=accession_no,
        form=form,
        filing_date=filing_date,
        period_of_report=period_of_report,
        cells=cells,
        text_chunks=text_chunks,
    )
