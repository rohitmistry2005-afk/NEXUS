"""Registry mapping document types to their processor implementations."""

from __future__ import annotations

from backend.app.core.exceptions import UnsupportedDocumentTypeError
from backend.app.ingestion.processors.audio_processor import AudioDocumentProcessor
from backend.app.ingestion.processors.base import BaseDocumentProcessor
from backend.app.ingestion.processors.docx_processor import DocxDocumentProcessor
from backend.app.ingestion.processors.image_processor import ImageDocumentProcessor
from backend.app.ingestion.processors.markdown_processor import MarkdownDocumentProcessor
from backend.app.ingestion.processors.pdf_processor import PdfDocumentProcessor
from backend.app.ingestion.processors.structured_processor import (
    CsvDocumentProcessor,
    XlsxDocumentProcessor,
)
from backend.app.ingestion.processors.text_processor import TextDocumentProcessor
from backend.app.ingestion.processors.video_processor import VideoDocumentProcessor


class ProcessorRegistry:
    """Selects the appropriate document processor by canonical document_type or extension."""

    def __init__(self) -> None:
        self._by_type: dict[str, BaseDocumentProcessor] = {}
        self._by_ext: dict[str, BaseDocumentProcessor] = {}

    def register(self, processor: BaseDocumentProcessor) -> None:
        self._by_type[processor.document_type] = processor
        for ext in processor.supported_extensions:
            self._by_ext[ext.lower()] = processor

    def get_by_type(self, document_type: str) -> BaseDocumentProcessor:
        proc = self._by_type.get(document_type.lower())
        if proc is None:
            raise UnsupportedDocumentTypeError(
                f"No document processor registered for type '{document_type}'."
            )
        return proc

    def get_by_extension(self, extension: str) -> BaseDocumentProcessor:
        proc = self._by_ext.get(extension.lower())
        if proc is None:
            raise UnsupportedDocumentTypeError(
                f"No document processor registered for extension '{extension}'."
            )
        return proc

    def supported_types(self) -> list[str]:
        return sorted(self._by_type.keys())


def create_default_processor_registry() -> ProcessorRegistry:
    registry = ProcessorRegistry()
    registry.register(PdfDocumentProcessor())
    registry.register(DocxDocumentProcessor())
    registry.register(TextDocumentProcessor())
    registry.register(MarkdownDocumentProcessor())
    registry.register(ImageDocumentProcessor())
    csv_proc = CsvDocumentProcessor()
    registry.register(csv_proc)
    registry._by_type["tsv"] = csv_proc
    registry.register(XlsxDocumentProcessor())
    registry.register(AudioDocumentProcessor())
    registry.register(VideoDocumentProcessor())
    return registry
