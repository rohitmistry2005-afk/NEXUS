"""Standalone image document processor delegating OCR and asset storage safely."""

from __future__ import annotations

from pathlib import Path

from backend.app.ingestion.contracts import ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.vision.image_validator import SUPPORTED_IMAGE_EXTENSIONS, ImageValidator


class ImageDocumentProcessor(BaseDocumentProcessor):
    """Validates standalone image files and extracts image dimensions and format metadata."""

    document_type = "image"
    supported_extensions = tuple(SUPPORTED_IMAGE_EXTENSIONS.keys())
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        ctx.check_cancelled()
        ext = file_path.suffix.lower()
        info = ImageValidator(ctx.settings).validate_file(file_path, expected_extension=ext)
        ctx.report_work(1, 1)
        size_bytes = file_path.stat().st_size
        return ExtractionResult(
            source_id=source_id,
            document_type="image",
            document_metadata={
                "format": info.format_name,
                "media_type": info.media_type,
                "width": info.width,
                "height": info.height,
                "mode": info.mode,
                "has_exif_orientation": info.has_exif_orientation,
            },
            units=[],
            page_count=1,
            ocr_required=False,
            ocr_pages=[],
            extraction_completeness="COMPLETE",
            warnings=[],
            stats={"width": info.width, "height": info.height, "file_size_bytes": size_bytes},
        )
