"""Document processor plugin for Phase 9 validated video containers (MP4, MOV, MKV, WebM)."""

from __future__ import annotations

from pathlib import Path

from backend.app.ingestion.contracts import ExtractionResult
from backend.app.ingestion.processors.base import BaseDocumentProcessor, ProcessorContext
from backend.app.video.contracts import SUPPORTED_VIDEO_EXTENSIONS
from backend.app.video.video_validator import VideoValidator


class VideoDocumentProcessor(BaseDocumentProcessor):
    """Validates video containers and extracts stream metadata before Stage 2.8 processing."""

    document_type = "video"
    supported_extensions = tuple(SUPPORTED_VIDEO_EXTENSIONS.keys())
    processor_version = "1.0"

    def extract(
        self,
        *,
        source_id: str,
        file_path: Path,
        ctx: ProcessorContext,
    ) -> ExtractionResult:
        ctx.check_cancelled()
        meta = VideoValidator(ctx.settings).validate_video_file(
            file_path, original_filename=file_path.name
        )
        ctx.report_work(1, 1)
        return ExtractionResult(
            source_id=source_id,
            document_type="video",
            document_metadata={
                "container_format": meta.container_format,
                "codec": meta.codec,
                "duration_ms": meta.duration_ms,
                "duration_source": meta.duration_source,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "rotation_degrees": meta.rotation_degrees,
                "has_audio": meta.has_audio,
                "audio_codec": meta.audio_codec,
                "audio_sample_rate": meta.audio_sample_rate,
                "audio_channels": meta.audio_channels,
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
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "has_audio": meta.has_audio,
                "file_size_bytes": meta.file_size_bytes,
            },
        )
