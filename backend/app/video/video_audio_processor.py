"""Bounded extraction & Whisper transcription of optional video audio tracks."""

from __future__ import annotations

import threading
from pathlib import Path

from backend.app.audio.contracts import AudioMetadata, TranscriptionOutput
from backend.app.audio.whisper_engine import WhisperTranscriptionEngine
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioDecodingError,
    AudioModelUnavailableError,
    GenerationCancelledError,
)
from backend.app.core.model_manager import ModelManager
from backend.app.video.contracts import VideoMetadata


class VideoAudioProcessor:
    """Reuses BoundedAudioDecoder + WhisperTranscriptionEngine on the canonical video timeline."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def process_video_audio(
        self,
        *,
        file_path: Path,
        metadata: VideoMetadata,
        model_manager: ModelManager,
        requested_language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[AudioMetadata | None, TranscriptionOutput | None, str, list[str]]:
        """Transcribe optional video audio stream cleanly without duplicating pipeline logic."""
        if not metadata.has_audio or metadata.audio_stream_index is None:
            return None, None, "NO_AUDIO", []

        if not self._settings.audio_enabled:
            return (
                None,
                None,
                "FAILED",
                ["Audio transcription disabled via NEXUS_AUDIO_ENABLED=false."],
            )

        audio_meta = AudioMetadata(
            container_format=metadata.container_format,
            codec=metadata.audio_codec or "unknown",
            duration_ms=metadata.duration_ms,
            duration_source=metadata.duration_source,
            sample_rate=metadata.audio_sample_rate or self._settings.audio_target_sample_rate,
            channels=metadata.audio_channels or 1,
            bitrate=None,
            stream_index=metadata.audio_stream_index,
            file_size_bytes=metadata.file_size_bytes,
            media_type=metadata.media_type,
            decoder_backend="pyav",
            warnings=[],
            timeline_metadata=dict(metadata.timeline_metadata),
        )

        engine = WhisperTranscriptionEngine(
            settings=self._settings,
            model_manager=model_manager,
        )
        try:
            tr_out = engine.transcribe_file(
                file_path,
                metadata=audio_meta,
                requested_language=requested_language,
                cancel_event=cancel_event,
            )
            if tr_out.status == "NO_SPEECH_DETECTED":
                return audio_meta, tr_out, "NO_SPEECH_DETECTED", list(tr_out.warnings)
            status = "PARTIAL" if tr_out.processing_completeness == "PARTIAL" else "COMPLETED"
            return audio_meta, tr_out, status, list(tr_out.warnings)
        except GenerationCancelledError:
            raise
        except (AudioDecodingError, AudioModelUnavailableError) as exc:
            return (
                audio_meta,
                None,
                "FAILED",
                [f"Video audio track transcription degraded safely: {exc}"],
            )
        except Exception as exc:
            return (
                audio_meta,
                None,
                "FAILED",
                [f"Video audio track error: {exc}"],
            )
