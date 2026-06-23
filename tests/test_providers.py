import os

import pytest

from src.config import Settings
from src.providers.factory import get_provider


def test_unknown_provider_raises():
    settings = Settings(llm_provider="not-a-real-provider")
    with pytest.raises(ValueError):
        get_provider(settings)


def test_gemini_missing_key_raises():
    settings = Settings(llm_provider="gemini", gemini_api_key=None)
    with pytest.raises(ValueError):
        get_provider(settings)


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="requires GEMINI_API_KEY")
def test_default_provider_returns_completion():
    settings = Settings()
    provider = get_provider(settings)
    completion = provider.complete("Reply with exactly the word: pong")
    assert "pong" in completion.text.lower()


def _ollama_reachable() -> bool:
    import requests

    try:
        requests.get("http://localhost:11434/api/version", timeout=2)
        return True
    except requests.RequestException:
        return False


@pytest.mark.skipif(not _ollama_reachable(), reason="requires a local Ollama server")
def test_ollama_provider_returns_completion():
    settings = Settings(llm_provider="ollama")
    provider = get_provider(settings)
    completion = provider.complete("Reply with exactly the word: pong")
    assert "pong" in completion.text.lower()
