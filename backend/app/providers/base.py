"""Abstract interface implemented by all NEXUS generation providers."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from backend.app.providers.contracts import (
    GenerationRequest,
    GenerationResponse,
    ProviderAvailabilityStatus,
)


class GenerationProvider(ABC):
    """Provider-independent interface decoupling RAG orchestration from LLM APIs."""

    @property
    @abstractmethod
    def provider_id(self) -> str:
        ...

    @property
    @abstractmethod
    def is_external(self) -> bool:
        ...

    @abstractmethod
    def validate_config(self) -> tuple[bool, str | None]:
        ...

    @abstractmethod
    def get_availability(self) -> dict[str, Any]:
        ...

    def status(self) -> ProviderAvailabilityStatus:
        info = self.get_availability()
        return ProviderAvailabilityStatus(info["status"])

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> GenerationResponse:
        ...

    def generate_stream(
        self,
        request: GenerationRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Default non-token streaming fallback emitting final validated payload."""
        resp = self.generate(request, cancel_event=cancel_event)
        yield {"type": "complete", "response": resp}

    def estimate_tokens(self, text: str) -> int:
        """Conservative local character-based estimate (distinct from provider token usage)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return 0
        return max(1, len(cleaned) // 4)

    def shutdown(self) -> None:
        return None
