"""Local Ollama implementation, behind the same LLMProvider interface.

Used to decouple dev-iteration eval runs from hosted-API rate limits/quotas —
the configured cloud provider (Gemini/Anthropic) is still what produces any
number reported as a final result.
"""
from __future__ import annotations

import requests

from src.providers.base import Completion, LLMProvider

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaProvider(LLMProvider):
    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")

    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        payload = {
            "model": self._model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {"temperature": temperature},
        }
        response = requests.post(f"{self._base_url}/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return Completion(text=data["response"], model=self._model, raw=None)
