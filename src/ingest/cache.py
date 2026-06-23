"""Local cache of parsed filings, keyed by ticker + accession number.

Avoids re-hitting EDGAR on every dev iteration. Raw HTML/XBRL is left to
edgartools' own local cache; this stores our parsed FilingDocument as JSON.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.ingest.models import FilingDocument

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "filings"


def _cache_path(ticker: str, accession_no: str) -> Path:
    safe_accession = accession_no.replace("/", "-")
    return CACHE_DIR / ticker.upper() / f"{safe_accession}.json"


def save_parsed(doc: FilingDocument) -> Path:
    path = _cache_path(doc.ticker, doc.accession_no)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc.to_dict(), indent=2))
    return path


def load_parsed(ticker: str, accession_no: str) -> FilingDocument | None:
    path = _cache_path(ticker, accession_no)
    if not path.exists():
        return None
    return FilingDocument.from_dict(json.loads(path.read_text()))


def get_or_fetch_parsed(ticker: str, accession_no: str, fetch_fn) -> FilingDocument:
    """fetch_fn() -> FilingDocument, only called on cache miss."""
    cached = load_parsed(ticker, accession_no)
    if cached is not None:
        return cached
    doc = fetch_fn()
    save_parsed(doc)
    return doc
