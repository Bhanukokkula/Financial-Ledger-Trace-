from __future__ import annotations

from google import genai

from src.providers.base import Completion, LLMProvider


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        config = {"temperature": temperature}
        if system:
            config["system_instruction"] = system
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=config,
        )
        return Completion(text=response.text, model=self._model, raw=None)
