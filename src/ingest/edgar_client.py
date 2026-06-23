"""Thin wrapper around edgartools for fetching real 10-K/10-Q filings."""
from __future__ import annotations

from functools import lru_cache

import edgar

from src.config import settings


@lru_cache(maxsize=1)
def _identity_set() -> bool:
    if not settings.edgar_user_agent:
        raise ValueError("EDGAR_USER_AGENT is not set (SEC requires a real contact identifier)")
    edgar.set_identity(settings.edgar_user_agent)
    return True


def fetch_latest_filing(ticker: str, form: str = "10-K", index: int = 0):
    """Fetch the nth-latest filing of the given form for a ticker, parsed into edgartools' object model."""
    _identity_set()
    company = edgar.Company(ticker)
    result = company.get_filings(form=form).latest(index + 1)
    # .latest(1) returns a single Filing; .latest(n>1) returns a Filings collection.
    filing = result[index] if index > 0 else result
    return filing.obj(), filing
