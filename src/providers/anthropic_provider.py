"""Anthropic implementation, behind the same LLMProvider interface as Gemini.

Stub for M0: not exercised by default (LLM_PROVIDER=gemini), but wired so
swapping providers is a one-line config change, not a code change.
"""
from __future__ import annotations

import anthropic

from src.providers.base import Completion, LLMProvider


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            temperature=temperature,
            system=system or "",
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(text=text, model=self._model, raw=None)
