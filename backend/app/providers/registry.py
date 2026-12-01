"""Registry coordinating local extractive and external Gemini generation providers."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import InvalidChatRequestError
from backend.app.providers.base import GenerationProvider
from backend.app.providers.gemini_provider import GeminiGenerationProvider
from backend.app.providers.local_extractive_provider import LocalExtractiveProvider


class GenerationProviderRegistry:
    """Manages available generation providers and reports real configuration status."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._providers: dict[str, GenerationProvider] = {
            "local": LocalExtractiveProvider(settings),
            "gemini": GeminiGenerationProvider(settings),
        }

    def register(self, provider: GenerationProvider) -> None:
        self._providers[provider.provider_id] = provider

    def get(self, provider_id: str) -> GenerationProvider:
        key = (provider_id or self._settings.generation_provider).strip().lower()
        provider = self._providers.get(key)
        if provider is None:
            raise InvalidChatRequestError(
                f"Unsupported generation provider '{provider_id}'.",
                details={"supported_providers": sorted(self._providers.keys())},
            )
        return provider

    def list_availability(self) -> dict[str, Any]:
        return {
            "default_provider": self._settings.generation_provider,
            "generation_enabled": self._settings.generation_enabled,
            "allow_external_generation": self._settings.allow_external_generation,
            "providers": [p.get_availability() for p in self._providers.values()],
        }

    def shutdown(self) -> None:
        for provider in self._providers.values():
            provider.shutdown()
