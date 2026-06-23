"""Re-fetch and re-parse the real 10-K filings used as test fixtures.

Only needs to run when the fixture set changes (new ticker, new period).
Requires EDGAR_USER_AGENT set (see .env.example) and live network access.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.ingest.edgar_client import fetch_latest_filing
from src.ingest.parser import parse_filing

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "filings"

TICKERS = ["AAPL", "KO"]


def main() -> None:
    for ticker in TICKERS:
        obj, filing = fetch_latest_filing(ticker, "10-K")
        doc = parse_filing(obj, ticker, filing.accession_no, filing.form, str(filing.filing_date), filing.company)
        out_dir = FIXTURES_DIR / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{filing.accession_no}.json"
        out_path.write_text(json.dumps(doc.to_dict(), indent=2))
        print(f"{ticker} -> {out_path} ({len(doc.cells)} cells, {len(doc.text_chunks)} text chunks)")


if __name__ == "__main__":
    main()
