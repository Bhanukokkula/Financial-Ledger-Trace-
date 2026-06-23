from __future__ import annotations

from src.config import Settings
from src.providers.base import LLMProvider


def get_provider(settings: Settings) -> LLMProvider:
    """Build the configured LLMProvider. The only place provider names are switched on."""
    if settings.llm_provider == "gemini":
        from src.providers.gemini_provider import GeminiProvider

        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        return GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model)

    if settings.llm_provider == "anthropic":
        from src.providers.anthropic_provider import AnthropicProvider

        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        return AnthropicProvider(api_key=settings.anthropic_api_key, model=settings.anthropic_model)

    if settings.llm_provider == "ollama":
        from src.providers.ollama_provider import OllamaProvider

        return OllamaProvider(model=settings.ollama_model, base_url=settings.ollama_base_url)

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
