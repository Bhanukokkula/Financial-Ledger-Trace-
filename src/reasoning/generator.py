"""Calls the LLM provider to produce a Program-of-Thought snippet, then
extracts the executable code from its response.
"""
from __future__ import annotations

import re

from src.providers.base import LLMProvider
from src.reasoning.prompt import COT_SYSTEM_PROMPT, SYSTEM_PROMPT, build_cot_pot_prompt, build_pot_prompt
from src.store.documents import IndexDoc

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

_MODES = {
    "bare": (build_pot_prompt, SYSTEM_PROMPT),
    "cot": (build_cot_pot_prompt, COT_SYSTEM_PROMPT),
}


def extract_code(text: str) -> str:
    match = _CODE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()  # fall back to the raw response if the model didn't fence it


class ProgramGenerator:
    def __init__(self, provider: LLMProvider, mode: str = "bare") -> None:
        if mode not in _MODES:
            raise ValueError(f"Unknown PoT mode: {mode!r} (expected one of {sorted(_MODES)})")
        self.provider = provider
        self.mode = mode
        self._build_prompt, self._system_prompt = _MODES[mode]

    def generate(self, question: str, candidates: list[tuple[IndexDoc, float]]) -> str:
        prompt = self._build_prompt(question, candidates)
        completion = self.provider.complete(prompt, system=self._system_prompt)
        return extract_code(completion.text)
