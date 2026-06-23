"""Independent verifier: checks whether a sandbox-executed PoT program's
answer can actually be trusted, and abstains with a human-readable reason
when it can't. Every check is a concrete, testable heuristic over cell
metadata — not a second LLM call grading its own homework.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingest.models import Cell
from src.sandbox.executor import SandboxResult

_STOPWORDS = {
    "the", "a", "an", "what", "was", "were", "is", "are", "in", "of", "for",
    "did", "does", "do", "how", "much", "many", "to", "and", "or", "fiscal",
    "year", "report", "reported", "change", "from", "between",
}

# Heuristic, not a hard physical law: a sum/difference of same-unit, same-scale
# cells shouldn't blow up past 10x the largest input magnitude. Ratios/margins
# (division) always shrink magnitude, so this only ever catches genuine blowups.
_MAGNITUDE_SLACK = 10


@dataclass(frozen=True)
class VerificationResult:
    status: str  # "confirmed" | "abstain"
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)


def _tokenize(text: str) -> set[str]:
    # [a-z0-9]+ (not [a-z]+): year tokens like "2016" are often the only thing
    # that distinguishes otherwise-generic cell labels ("amount (in thousands)")
    # for a specific period — dropping digits made the relevance check blind
    # to exactly the questions that hinge on which year is being asked about.
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def _check_relevance(question: str, cells: list[Cell]) -> bool:
    q_tokens = _tokenize(question)
    if not q_tokens:
        return True
    for cell in cells:
        cell_tokens = _tokenize(cell.label)
        if q_tokens & cell_tokens:
            return True
    return False


def _check_magnitude_plausibility(answer: float | None, cells: list[Cell]) -> bool:
    if answer is None or not isinstance(answer, (int, float)):
        return False
    magnitudes = [abs(c.value) for c in cells if c.value != 0]
    if not magnitudes:
        return True
    return abs(answer) <= max(magnitudes) * _MAGNITUDE_SLACK


def verify(question: str, sandbox_result: SandboxResult, cell_lookup: dict[str, Cell]) -> VerificationResult:
    reasons: list[str] = []
    checks: dict[str, bool] = {}

    checks["execution_succeeded"] = sandbox_result.success
    if not sandbox_result.success:
        reasons.append(f"program execution failed: {sandbox_result.error}")
        return VerificationResult(status="abstain", reasons=reasons, checks=checks)

    unknown = [cid for cid in sandbox_result.accessed_cell_ids if cid not in cell_lookup]
    checks["cells_known"] = not unknown
    if unknown:
        reasons.append(f"program referenced unknown cell id(s): {unknown}")

    accessed_cells = [cell_lookup[cid] for cid in sandbox_result.accessed_cell_ids if cid in cell_lookup]

    checks["used_at_least_one_cell"] = len(accessed_cells) > 0
    if not accessed_cells:
        reasons.append("program did not reference any retrieved cell")

    relevant = _check_relevance(question, accessed_cells) if accessed_cells else False
    checks["cells_relevant_to_question"] = relevant
    if not relevant:
        labels = [c.label for c in accessed_cells]
        reasons.append(f"accessed cell labels don't appear relevant to the question: {labels}")

    units = {c.unit for c in accessed_cells}
    checks["units_consistent"] = len(units) <= 1
    if len(units) > 1:
        reasons.append(f"accessed cells use inconsistent units: {sorted(units)}")

    decimals = {c.decimals for c in accessed_cells if c.decimals is not None}
    checks["scale_consistent"] = len(decimals) <= 1
    if len(decimals) > 1:
        reasons.append(f"accessed cells use inconsistent reporting scale (decimals): {sorted(decimals)}")

    plausible = _check_magnitude_plausibility(sandbox_result.answer, accessed_cells)
    checks["magnitude_plausible"] = plausible
    if not plausible:
        reasons.append(f"computed answer {sandbox_result.answer} is implausible relative to the cells used")

    status = "confirmed" if all(checks.values()) else "abstain"
    return VerificationResult(status=status, reasons=reasons, checks=checks)
