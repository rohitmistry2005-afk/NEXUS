"""AudioAsset, AudioTranscript, AudioSegment persistence & ContentUnit conversion helpers."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.app.audio.audio_validator import AudioValidator
from backend.app.audio.contracts import AudioLifecycleStatus, AudioMetadata, TranscriptionOutput
from backend.app.audio.whisper_engine import WhisperTranscriptionEngine
from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.database.repositories.audio_repository import AudioRepository
from backend.app.ingestion.contracts import ExtractedContentUnit
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService


class AudioAssetManager:
    """Coordinates audio validation, Whisper inference, SQLite persistence, & lifecycle events."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._repo = AudioRepository()
        self._lifecycle = LifecycleService()

    def run_whisper_transcription(
        self,
        *,
        file_path: Path,
        original_filename: str,
        model_manager: ModelManager,
        requested_language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[AudioMetadata, TranscriptionOutput]:
        meta = AudioValidator(self._settings).validate_audio_file(
            file_path, original_filename=original_filename
        )
        engine = WhisperTranscriptionEngine(settings=self._settings, model_manager=model_manager)
        tr_out = engine.transcribe_file(
            file_path,
            metadata=meta,
            requested_language=requested_language,
            cancel_event=cancel_event,
        )
        return meta, tr_out

    def persist_audio_transcription(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_id: str,
        content_generation: int,
        original_storage_reference: str,
        original_file_hash: str,
        metadata: AudioMetadata,
        transcription: TranscriptionOutput | None,
    ) -> tuple[Any, Any | None, list[ExtractedContentUnit]]:
        self._repo.mark_stale_for_source(
            session, source_id=source_id, below_generation=content_generation
        )

        asset_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"nexus:audio_asset:{source_id}:gen:{content_generation}",
            )
        )
        asset_status = (
            transcription.status
            if transcription is not None
            else AudioLifecycleStatus.UPLOADED.value
        )
        effective_dur = (
            max(metadata.duration_ms, transcription.processed_duration_ms)
            if transcription is not None
            else metadata.duration_ms
        )
        tl_meta = dict(metadata.timeline_metadata or {})
        streams_map = tl_meta.get("streams") or {}
        st_info = streams_map.get(str(metadata.stream_index)) or {}
        asset = self._repo.create_asset(
            session,
            id=asset_id,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            content_generation=content_generation,
            original_storage_reference=original_storage_reference,
            original_file_hash=original_file_hash,
            container_format=metadata.container_format,
            codec=metadata.codec,
            duration_ms=effective_dur,
            source_sample_rate=metadata.sample_rate,
            source_channels=metadata.channels,
            source_bitrate=metadata.bitrate,
            media_type=metadata.media_type,
            processing_status=asset_status,
            stream_start_ms=int(st_info.get("start_time_ms") or 0),
            container_origin_ms=int(tl_meta.get("container_origin_ms") or 0),
            timing_provenance=(
                transcription.timing_provenance
                if transcription is not None
                else str(st_info.get("timing_provenance") or "pts_derived")
            ),
            metadata_json={
                "duration_source": metadata.duration_source,
                "decoder_backend": metadata.decoder_backend,
                "warnings": list(metadata.warnings),
                "timeline": tl_meta,
            },
        )

        if transcription is None:
            return asset, None, []

        tr_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"nexus:audio_tr:{source_id}:gen:{content_generation}",
            )
        )
        tr_obj = self._repo.create_transcript(
            session,
            id=tr_id,
            audio_asset_id=asset_id,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            content_generation=content_generation,
            model_id=transcription.model_id,
            model_revision=transcription.model_revision,
            requested_language=transcription.requested_language,
            detected_language=transcription.detected_language,
            language_detection_method=transcription.language_detection_method,
            transcription_config_json=transcription.transcription_config,
            transcription_config_hash=transcription.transcription_config_hash,
            segment_count=len(transcription.segments),
            processed_duration_ms=transcription.processed_duration_ms,
            declared_duration_ms=transcription.declared_duration_ms,
            decoded_duration_ms=transcription.decoded_duration_ms,
            decoded_sample_count=transcription.decoded_sample_count,
            corrupted_packet_count=transcription.corrupted_packet_count,
            estimated_lost_ms=transcription.estimated_lost_ms,
            silence_window_count=transcription.silence_window_count,
            coverage_metadata_json={
                "expected_window_count": transcription.expected_window_count,
                "completed_window_count": transcription.completed_window_count,
                "timing_provenance": transcription.timing_provenance,
                "missing_ranges": transcription.missing_ranges,
                "timeline_discontinuities": transcription.timeline_discontinuities,
            },
            processing_completeness=transcription.processing_completeness,
            processing_duration_ms=transcription.processing_duration_ms,
            transcript_hash=transcription.transcript_hash,
            status=transcription.status,
            warnings_json=transcription.warnings or None,
        )

        seg_rows: list[dict[str, Any]] = []
        units: list[ExtractedContentUnit] = []
        for seg in transcription.segments:
            seg_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:audio_seg:{tr_id}:{seg.segment_index}",
                )
            )
            seg_rows.append(
                {
                    "id": seg_id,
                    "transcript_id": tr_id,
                    "audio_asset_id": asset_id,
                    "knowledge_base_id": knowledge_base_id,
                    "source_id": source_id,
                    "content_generation": content_generation,
                    "segment_index": seg.segment_index,
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "original_text": seg.original_text,
                    "normalized_text": seg.normalized_text,
                    "language": seg.language,
                    "timing_provenance": str(
                        seg.timing_metadata.get("timing_provenance", "whisper_segment_timestamps")
                    ),
                    "timing_metadata_json": seg.timing_metadata,
                    "confidence_metadata_json": seg.confidence_metadata,
                    "warnings_json": seg.warnings or None,
                }
            )
            units.append(
                ExtractedContentUnit(
                    unit_type="audio_segment",
                    sequence_index=seg.segment_index,
                    raw_text=seg.original_text,
                    normalized_text=seg.normalized_text,
                    page_number=None,
                    paragraph_index=seg.segment_index,
                    metadata={
                        "modality": "audio_transcript",
                        "audio_asset_id": asset_id,
                        "audio_transcript_id": tr_id,
                        "audio_segment_id": seg_id,
                        "audio_start_ms": seg.start_ms,
                        "audio_end_ms": seg.end_ms,
                        "segment_index": seg.segment_index,
                        "language": seg.language,
                        "model_id": transcription.model_id,
                        "model_revision": transcription.model_revision,
                        "timing_provenance": seg.timing_metadata.get(
                            "timing_provenance", "whisper_segment_timestamps"
                        ),
                    },
                    extraction_status="COMPLETE",
                    processor_version="whisper-tiny-1.0",
                )
            )

        if seg_rows:
            self._repo.create_segments_batch(session, seg_rows)

        self._lifecycle.record_event(
            session,
            source_id=source_id,
            knowledge_base_id=knowledge_base_id,
            content_generation=content_generation,
            event_type=LifecycleEventType.AUDIO_TRANSCRIPTION_COMPLETED,
            payload={
                "audio_asset_id": asset_id,
                "transcript_id": tr_id,
                "segment_count": len(seg_rows),
                "detected_language": transcription.detected_language,
                "status": transcription.status,
            },
            status="COMPLETED",
        )
        return asset, tr_obj, units
