"""FinQA loader + adapter.

FinQA ships each example as its own self-contained mini "filing": a table
plus surrounding narrative text, a question, and a gold numeric answer (plus
a gold arithmetic program we use only for evaluation, never feed to the
model). We adapt each example into the same Cell/FilingDocument shapes the
real EDGAR pipeline produces so the existing retriever, PoT generator,
sandbox, and verifier all run unchanged — only the adapter is benchmark
specific.

Real XBRL metadata (concept, balance, decimals/scale) doesn't exist for
FinQA's plain-text tables, so those fields are left None on synthetic cells;
the verifier's unit/scale checks degrade gracefully (an empty/singleton set
of "unknown" values trivially passes) rather than raising.
"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import date
from pathlib import Path

from src.ingest.models import Cell, FilingDocument, TextChunk

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "finqa"
GITHUB_BASE = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset"

_NUM_RE = re.compile(r"-?[\d,]*\.?\d+")


def fetch_split(split: str) -> list[dict]:
    """split: 'train' | 'dev' | 'test'. Downloads once, then reads from local cache."""
    path = CACHE_DIR / f"{split}.json"
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        url = f"{GITHUB_BASE}/{split}.json"
        urllib.request.urlretrieve(url, path)
    return json.loads(path.read_text())


def parse_value(raw: str) -> float | None:
    """Parse FinQA's table cell text into a float, or None if not numeric.

    Handles '$ 5735', '-32 ( 32 )' (parens-negative convention), '14.2%', '1,234'.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.lower() in {"n/a", "-", "—", "na"}:
        return None
    is_percent = "%" in text
    match = _NUM_RE.search(text.replace(",", ""))
    if not match:
        return None
    value = float(match.group())
    if "(" in text and text.strip().startswith("-"):
        value = -abs(value)  # '-32 ( 32 )' already has a leading '-': keep as negative
    if is_percent:
        value = value / 100.0
    return value


def example_to_filing_document(example: dict) -> FilingDocument:
    example_id = example["id"]
    table = example.get("table", [])
    cells: list[Cell] = []

    header = table[0] if table else []
    for row_idx, row in enumerate(table[1:], start=1):
        row_label = row[0] if row else ""
        for col_idx, raw_value in enumerate(row[1:], start=1):
            value = parse_value(raw_value)
            if value is None:
                continue
            col_label = header[col_idx] if col_idx < len(header) else f"col{col_idx}"
            label = f"{row_label} ({col_label})" if col_label else row_label
            cell_id = f"{example_id}|row{row_idx}|col{col_idx}"
            cells.append(
                Cell(
                    cell_id=cell_id,
                    ticker=example_id,
                    accession_no=example_id,
                    statement="benchmark_table",
                    concept="finqa_table_cell",
                    label=label,
                    period_type="instant",
                    period_start=None,
                    period_end=date(2000, 1, 1),  # FinQA tables don't carry real dates
                    fiscal_year=0,
                    value=value,
                    unit="usd",
                    decimals=None,
                    balance=None,
                )
            )

    text_chunks = []
    pre_text = " ".join(example.get("pre_text", []))
    post_text = " ".join(example.get("post_text", []))
    if pre_text:
        text_chunks.append(TextChunk(chunk_id=f"{example_id}|pre_text", ticker=example_id, accession_no=example_id, section="pre_text", text=pre_text))
    if post_text:
        text_chunks.append(TextChunk(chunk_id=f"{example_id}|post_text", ticker=example_id, accession_no=example_id, section="post_text", text=post_text))

    return FilingDocument(
        ticker=example_id,
        company_name=example.get("filename", example_id),
        accession_no=example_id,
        form="finqa_example",
        filing_date="",
        period_of_report="",
        cells=cells,
        text_chunks=text_chunks,
    )


def example_question_and_gold(example: dict) -> tuple[str, float]:
    qa = example["qa"]
    return qa["question"], float(qa["exe_ans"])
