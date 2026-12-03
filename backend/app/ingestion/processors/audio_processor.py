"""Document processor plugin for Phase 8 validated audio formats (WAV, MP3, FLAC, M4A, OGG)."""

from __future__ import annotations

from pathlib import Path

from backend.app.audio.audio_validator import AudioValidator
from backend.app.audio.contracts import SUPPORTED_AUDIO_EXTENSIONS
from backend.app.ingestion.contracts import ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext


class AudioDocumentProcessor(BaseDocumentProcessor):
    """Validates audio containers & extracts authoritative audio stream metadata."""

    document_type = "audio"
    supported_extensions = tuple(SUPPORTED_AUDIO_EXTENSIONS.keys())
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        ctx.check_cancelled()
        meta = AudioValidator(ctx.settings).validate_audio_file(
            file_path, original_filename=file_path.name
        )
        ctx.report_work(1, 1)
        return ExtractionResult(
            source_id=source_id,
            document_type="audio",
            document_metadata={
                "container_format": meta.container_format,
                "codec": meta.codec,
                "duration_ms": meta.duration_ms,
                "duration_source": meta.duration_source,
                "sample_rate": meta.sample_rate,
                "channels": meta.channels,
                "bitrate": meta.bitrate,
                "stream_index": meta.stream_index,
                "file_size_bytes": meta.file_size_bytes,
                "media_type": meta.media_type,
                "decoder_backend": meta.decoder_backend,
            },
            units=[],
            page_count=1,
            ocr_required=False,
            ocr_pages=[],
            extraction_completeness="COMPLETE",
            warnings=list(meta.warnings),
            stats={
                "duration_ms": meta.duration_ms,
                "sample_rate": meta.sample_rate,
                "channels": meta.channels,
                "file_size_bytes": meta.file_size_bytes,
            },
        )
