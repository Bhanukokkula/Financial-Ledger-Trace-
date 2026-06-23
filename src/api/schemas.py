"""Pydantic request/response models for the /ask endpoint."""
from __future__ import annotations

from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    k: int = 5


class SourceCell(BaseModel):
    cell_id: str
    ticker: str
    label: str
    value: float
    unit: str
    statement: str
    fiscal_year: int
    period_start: str | None
    period_end: str


class VerificationChecks(BaseModel):
    checks: dict[str, bool]
    reasons: list[str]


class AskResponse(BaseModel):
    question: str
    code: str | None
    status: str  # "confirmed" | "abstain"
    final_answer: float | None
    raw_sandbox_answer: float | None
    abstain_reason: str | None
    source_cells: list[SourceCell]
    verification: VerificationChecks
