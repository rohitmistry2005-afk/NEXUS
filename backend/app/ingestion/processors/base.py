"""Base abstraction and execution context for document processors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.ingestion.contracts import ExtractionResult


@dataclass
class ProcessorContext:
    """Execution callbacks and resource boundaries passed into a processor."""

    settings: Settings
    cancellation_check: Callable[[], None]
    progress_callback: Callable[[int, int], None] | None = None

    def check_cancelled(self) -> None:
        self.cancellation_check()

    def report_work(self, completed: int, total: int) -> None:
        if self.progress_callback is not None and total > 0:
            self.progress_callback(completed, total)


class BaseDocumentProcessor(ABC):
    """Abstract processor interface implemented per document modality/format."""

    document_type: str
    supported_extensions: tuple[str, ...]
    processor_version: str = "1.0"

    @abstractmethod
    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        """Extract structured ContentUnits and metadata from a validated file."""
        ...
