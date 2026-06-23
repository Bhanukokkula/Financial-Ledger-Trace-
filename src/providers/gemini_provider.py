from __future__ import annotations

import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from src.providers.base import Completion, LLMProvider

_RETRYABLE_STATUS = {429, 503, 504}
_MAX_RETRIES = 4
_BASE_BACKOFF_SECONDS = 2.0
_REQUEST_TIMEOUT_MS = 90_000  # without this, a hung connection blocks forever — found during eval run, not a hypothetical


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key, http_options=genai_types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS))
        self._model = model

    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        config = {"temperature": temperature}
        if system:
            config["system_instruction"] = system

        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                )
                return Completion(text=response.text, model=self._model, raw=None)
            except genai_errors.APIError as exc:
                last_error = exc
                if exc.code not in _RETRYABLE_STATUS or attempt == _MAX_RETRIES - 1:
                    raise
                time.sleep(_BASE_BACKOFF_SECONDS * (2**attempt))  # transient overload/rate-limit — back off and retry
        raise last_error  # pragma: no cover - loop always returns or raises above
