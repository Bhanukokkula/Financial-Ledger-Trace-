"""Naive-LLM baseline: the model reads the context and does arithmetic in
free text, the way most "chat with your 10-K" tools work. No retrieval, no
PoT, no sandbox, no verifier — this is what the full system is measured
against to show what verifiable execution actually buys.
"""
from __future__ import annotations

import re

from src.ingest.models import FilingDocument
from src.providers.base import LLMProvider

_ANSWER_RE = re.compile(r"-?[\d,]*\.?\d+")

_SYSTEM_PROMPT = (
    "You are a financial analyst. Read the context and answer the question with a single "
    "number. Show your reasoning, then end your response with a final line in exactly this "
    "format: Final Answer: <number>"
)


def _render_context(doc: FilingDocument) -> str:
    parts = []
    for chunk in doc.text_chunks:
        parts.append(chunk.text)
    if doc.cells:
        parts.append("Table:")
        for cell in doc.cells:
            parts.append(f"{cell.label}: {cell.value}")
    return "\n".join(parts)


def extract_final_number(text: str) -> float | None:
    match = re.search(r"Final Answer:\s*(-?[\d,]*\.?\d+%?)", text, re.IGNORECASE)
    candidate = match.group(1) if match else None
    if candidate is None:
        # fall back to the last number anywhere in the response
        all_nums = _ANSWER_RE.findall(text)
        candidate = all_nums[-1] if all_nums else None
    if candidate is None:
        return None
    is_percent = "%" in candidate
    candidate = candidate.replace(",", "").replace("%", "")
    try:
        value = float(candidate)
    except ValueError:
        return None
    return value / 100.0 if is_percent else value


def naive_baseline_answer(provider: LLMProvider, question: str, doc: FilingDocument) -> float | None:
    context = _render_context(doc)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    completion = provider.complete(prompt, system=_SYSTEM_PROMPT)
    return extract_final_number(completion.text)
