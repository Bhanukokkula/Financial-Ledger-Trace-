"""Turn Cells and TextChunks into flat (doc_id, text, metadata) records for indexing."""
from __future__ import annotations

from dataclasses import dataclass

from src.ingest.models import Cell, FilingDocument, TextChunk

_STATEMENT_PRETTY = {
    "income_statement": "income statement",
    "balance_sheet": "balance sheet",
    "cash_flow_statement": "cash flow statement",
}

_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class IndexDoc:
    doc_id: str
    text: str
    kind: str  # "cell" | "text"
    ticker: str
    accession_no: str
    ref_id: str  # cell_id for kind="cell", chunk_id for kind="text"


def _format_value(value: float) -> str:
    """Comma-grouped for whole numbers, plain decimal otherwise — avoids Python's
    'g' format silently switching to scientific notation for large magnitudes."""
    if value == int(value):
        return f"{value:,.0f}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def cell_to_text(cell: Cell, company_name: str) -> str:
    segment = f", segment/breakdown: {cell.segment_label}" if cell.segment_label else ""

    if cell.statement == "benchmark_table":
        # Benchmark adapters (e.g. FinQA) stamp cells with placeholder period/unit
        # metadata because the source plain-text tables don't carry real XBRL dates
        # or units — rendering those placeholders as if real (a fake "fiscal year 0
        # (2000-01-01)", a fabricated "usd" tag) actively misleads the model rather
        # than just being uninformative. Render only what's actually known: the
        # label (which already carries the row/column header text, including any
        # scale annotation like "(in millions)" present in the original table) and
        # the value.
        return f"{cell.ticker}'s {cell.label}: {_format_value(cell.value)}{segment}."

    statement = _STATEMENT_PRETTY.get(cell.statement, cell.statement)
    if cell.period_type == "duration":
        period_desc = f"for fiscal year {cell.fiscal_year} (the period from {cell.period_start} to {cell.period_end})"
    else:
        period_desc = f"as of the end of fiscal year {cell.fiscal_year} ({cell.period_end})"
    # Phrased as a direct answer sentence (not a terse key:value string) so it scores well
    # against natural-language questions under a cross-encoder trained on sentence pairs.
    # Uses the legal company name, not the ticker — questions say "Coca-Cola", not "KO",
    # and a ticker-only representation lost to investee-name lexical overlap (e.g. "Coca-Cola
    # FEMSA") in early testing.
    return (
        f"{company_name} ({cell.ticker})'s {cell.label} {period_desc}, as reported in the "
        f"{statement}, was {cell.value:,.0f} {cell.unit}{segment}."
    )


def _chunk_text(text: str, size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def filing_to_index_docs(doc: FilingDocument) -> list[IndexDoc]:
    index_docs: list[IndexDoc] = []
    for cell in doc.cells:
        index_docs.append(
            IndexDoc(
                doc_id=cell.cell_id,
                text=cell_to_text(cell, doc.company_name),
                kind="cell",
                ticker=doc.ticker,
                accession_no=doc.accession_no,
                ref_id=cell.cell_id,
            )
        )
    for chunk in doc.text_chunks:
        for i, piece in enumerate(_chunk_text(chunk.text)):
            index_docs.append(
                IndexDoc(
                    doc_id=f"{chunk.chunk_id}#{i}",
                    text=piece,
                    kind="text",
                    ticker=doc.ticker,
                    accession_no=doc.accession_no,
                    ref_id=chunk.chunk_id,
                )
            )
    return index_docs
