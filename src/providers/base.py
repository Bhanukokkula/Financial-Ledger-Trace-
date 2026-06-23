"""Provider-agnostic LLM interface. No provider-specific code outside this package."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    raw: dict | None = None


class LLMProvider(ABC):
    """Minimal interface every provider implementation must satisfy."""

    @abstractmethod
    def complete(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Completion:
        """Return a single text completion for the given prompt."""
        raise NotImplementedError
