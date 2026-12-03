"""Application service for Phase 8 AudioAsset, AudioTranscript, Segment, & Transcription jobs."""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import IntegrityError

from backend.app.audio.contracts import SUPPORTED_AUDIO_EXTENSIONS, format_timestamp_range
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ActiveIngestionConflictError,
    AudioAssetNotFoundError,
    AudioModelUnavailableError,
    EntityNotFoundError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.audio_repository import AudioRepository
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import SourceIndexStateRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus, validate_source_transition
from backend.app.jobs.dispatcher import JobDispatcher
from backend.app.jobs.queue import JobStatus, PersistentJobQueue
from backend.app.ml.model_download import verify_local_audio_model


class AudioService:
    """Manages audio asset inspection, transcript segment listing, and transcription jobs."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        queue: PersistentJobQueue,
        dispatcher: JobDispatcher,
        resource_guard: ResourceGuard,
    ) -> None:
        self._settings = settings
        self._db = db
        self._queue = queue
        self._dispatcher = dispatcher
        self._guard = resource_guard
        self._source_repo = SourceRepository()
        self._job_repo = JobRepository()
        self._audio_repo = AudioRepository()
        self._chunk_repo = ChunkRepository()
        self._state_repo = SourceIndexStateRepository()

    def _serialize_asset(
        self, asset: Any, tr: Any | None, *, file_size_bytes: int = 0
    ) -> dict[str, Any]:
        meta = dict(asset.metadata_json or {})
        return {
            "id": asset.id,
            "knowledge_base_id": asset.knowledge_base_id,
            "source_id": asset.source_id,
            "content_generation": asset.content_generation,
            "media_type": asset.media_type,
            "container_format": asset.container_format,
            "codec": asset.codec,
            "duration_ms": asset.duration_ms,
            "sample_rate": asset.source_sample_rate,
            "channels": asset.source_channels,
            "bitrate": asset.source_bitrate,
            "file_size_bytes": int(meta.get("file_size_bytes", file_size_bytes)),
            "decoder_backend": str(meta.get("decoder_backend", "pyav")),
            "stream_start_ms": getattr(asset, "stream_start_ms", 0),
            "container_origin_ms": getattr(asset, "container_origin_ms", 0),
            "timing_provenance": getattr(asset, "timing_provenance", "pts_derived"),
            "processing_status": asset.processing_status,
            "language": tr.detected_language if tr is not None else None,
            "transcript_id": tr.id if tr is not None else None,
            "segment_count": tr.segment_count if tr is not None else 0,
            "processing_completeness": tr.processing_completeness if tr is not None else None,
            "warnings": list(meta.get("warnings") or []),
            "created_at": asset.created_at,
            "updated_at": asset.updated_at,
        }

    def _serialize_segment(self, seg: Any) -> dict[str, Any]:
        return {
            "id": seg.id,
            "audio_asset_id": seg.audio_asset_id,
            "transcript_id": seg.transcript_id,
            "segment_index": seg.segment_index,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "display_range": format_timestamp_range(seg.start_ms, seg.end_ms),
            "original_text": seg.original_text,
            "normalized_text": seg.normalized_text,
            "language": seg.language,
            "timing_metadata": seg.timing_metadata_json or {},
            "confidence_metadata": seg.confidence_metadata_json or {},
            "warnings": list(seg.warnings_json or []),
            "created_at": seg.created_at,
        }

    def get_source_audio(self, source_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.", details={"source_id": source_id}
                )
            asset = self._audio_repo.get_active_asset_for_source(
                session, source_id=source_id, content_generation=src.content_generation
            )
            if asset is None:
                raise AudioAssetNotFoundError(
                    f"No active audio asset found for source '{source_id}'.",
                    details={"source_id": source_id},
                )
            tr = self._audio_repo.get_active_transcript_for_asset(session, audio_asset_id=asset.id)
            return self._serialize_asset(asset, tr, file_size_bytes=src.file_size_bytes)

    def get_source_transcript(
        self,
        source_id: str,
        *,
        offset: int = 0,
        limit: int = 200,
    ) -> dict[str, Any]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.", details={"source_id": source_id}
                )
            asset = self._audio_repo.get_active_asset_for_source(
                session, source_id=source_id, content_generation=src.content_generation
            )
            tr = (
                self._audio_repo.get_active_transcript_for_asset(session, audio_asset_id=asset.id)
                if asset is not None
                else None
            )
            if asset is None or tr is None:
                raise AudioAssetNotFoundError(
                    f"No active audio transcript found for source '{source_id}'.",
                    details={"source_id": source_id},
                )
            segs, total = self._audio_repo.list_segments_for_asset(
                session,
                audio_asset_id=asset.id,
                transcript_id=tr.id,
                offset=offset,
                limit=limit,
            )
            all_segs, _ = (
                self._audio_repo.list_segments_for_asset(
                    session, audio_asset_id=asset.id, transcript_id=tr.id, offset=0, limit=10000
                )
                if (offset > 0 or total > limit)
                else (segs, total)
            )
            full_text = " ".join(s.normalized_text for s in all_segs if s.normalized_text).strip()
            return {
                "id": tr.id,
                "audio_asset_id": tr.audio_asset_id,
                "source_id": tr.source_id,
                "knowledge_base_id": tr.knowledge_base_id,
                "content_generation": tr.content_generation,
                "model_id": tr.model_id,
                "model_revision": tr.model_revision,
                "detected_language": tr.detected_language,
                "language_probability": None,
                "full_text": full_text,
                "segment_count": tr.segment_count,
                "total_duration_ms": asset.duration_ms,
                "processed_duration_ms": tr.processed_duration_ms,
                "declared_duration_ms": getattr(tr, "declared_duration_ms", 0),
                "decoded_duration_ms": getattr(tr, "decoded_duration_ms", 0),
                "corrupted_packet_count": getattr(tr, "corrupted_packet_count", 0),
                "estimated_lost_ms": getattr(tr, "estimated_lost_ms", 0),
                "silence_window_count": getattr(tr, "silence_window_count", 0),
                "coverage_metadata": getattr(tr, "coverage_metadata_json", None),
                "processing_completeness": tr.processing_completeness,
                "status": tr.status,
                "warnings": list(tr.warnings_json or []),
                "segments": [self._serialize_segment(s) for s in segs],
                "total_segments": total,
                "offset": offset,
                "limit": limit,
                "created_at": tr.created_at,
                "updated_at": tr.updated_at,
            }

    def get_asset_status(self, asset_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            asset = self._audio_repo.get_asset(session, asset_id)
            if asset is None:
                raise AudioAssetNotFoundError(
                    f"Audio asset '{asset_id}' not found.", details={"audio_asset_id": asset_id}
                )
            src = self._source_repo.get_by_id(session, asset.source_id)
            tr = self._audio_repo.get_active_transcript_for_asset(session, audio_asset_id=asset.id)
            states = self._state_repo.list_by_source(session, asset.source_id)
            idx_state = states[0] if states else None
            chunk_rows, _ = self._chunk_repo.list_by_source(
                session,
                source_id=asset.source_id,
                offset=0,
                limit=10000,
            )
            chunks = sum(1 for c in chunk_rows if c.content_generation == asset.content_generation)
            payload = self._serialize_asset(
                asset, tr, file_size_bytes=src.file_size_bytes if src is not None else 0
            )
            payload.update(
                {
                    "chunk_count": chunks,
                    "index_status": idx_state.index_status if idx_state is not None else None,
                    "active_indexed_generation": (
                        idx_state.active_content_generation if idx_state is not None else 0
                    ),
                }
            )
            return payload

    def list_asset_segments(
        self,
        asset_id: str,
        *,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        if start_ms_gte is not None and end_ms_lte is not None and end_ms_lte <= start_ms_gte:
            raise ValidationError("end_ms_lte must be strictly greater than start_ms_gte.")
        with self._db.session_scope() as session:
            asset = self._audio_repo.get_asset(session, asset_id)
            if asset is None:
                raise AudioAssetNotFoundError(
                    f"Audio asset '{asset_id}' not found.", details={"audio_asset_id": asset_id}
                )
            tr = self._audio_repo.get_active_transcript_for_asset(session, audio_asset_id=asset.id)
            segs, total = self._audio_repo.list_segments_for_asset(
                session,
                audio_asset_id=asset.id,
                transcript_id=tr.id if tr is not None else None,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                offset=offset,
                limit=limit,
            )
            return [self._serialize_segment(s) for s in segs], total

    def queue_transcription(
        self,
        *,
        source_id: str,
        language: str | None = None,
        priority: int = 5,
    ) -> IngestionJob:
        if not self._settings.audio_enabled:
            raise AudioModelUnavailableError(
                "Audio transcription is disabled by NEXUS_AUDIO_ENABLED=false."
            )
        ver = verify_local_audio_model(self._settings)
        if not ver.verified:
            raise AudioModelUnavailableError(
                f"Local Whisper Tiny model is not verified: {ver.reason}",
                details={"status": ver.status},
            )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.", details={"source_id": source_id}
                )
            if not source.storage_verified or source.source_origin != "UPLOADED":
                raise SourceIntegrityError(
                    "Metadata-only source cannot be transcribed without an uploaded audio file.",
                    details={"source_id": source_id},
                )
            ext = source.file_extension.lower()
            if ext not in SUPPORTED_AUDIO_EXTENSIONS:
                raise ValidationError(
                    f"Audio transcription only supports {sorted(SUPPORTED_AUDIO_EXTENSIONS)}, "
                    f"not '{ext}'."
                )
            if source.status in (SourceStatus.QUEUED.value, SourceStatus.PROCESSING.value):
                raise ActiveIngestionConflictError(
                    "Cannot queue transcription while source is currently queued or processing.",
                    details={"source_id": source_id, "status": source.status},
                )
            if source.status == SourceStatus.DELETING.value:
                raise ActiveIngestionConflictError("Source is marked for deletion.")
            if self._job_repo.list_active_for_source(session, source_id):
                raise ActiveIngestionConflictError(
                    "An active job is already pending or running for this source.",
                    details={"source_id": source_id},
                )

            est_peak = max(8 * 1024 * 1024, source.file_size_bytes * 2)
            self._guard.evaluate(
                estimated_peak_storage_bytes=est_peak,
                is_heavy=True,
                is_storage_intensive=False,
                force_refresh=True,
            )
            previous_status = source.status
            validate_source_transition(SourceStatus(source.status), SourceStatus.QUEUED)
            source.status = SourceStatus.QUEUED.value
            source.error_message = None
            try:
                job = self._job_repo.create(
                    session,
                    knowledge_base_id=source.knowledge_base_id,
                    source_id=source.id,
                    job_type="audio_transcription",
                    status=JobStatus.QUEUED.value,
                    priority=max(1, min(10, priority)),
                    max_attempts=self._settings.default_max_job_attempts,
                    payload_json={
                        "source_id": source.id,
                        "file_size_bytes": source.file_size_bytes,
                        "language": language,
                        "previous_source_status": previous_status,
                    },
                )
            except IntegrityError as exc:
                raise ActiveIngestionConflictError(
                    "An active job already exists for this source.",
                    details={"source_id": source_id},
                ) from exc

        self._dispatcher.notify()
        return job
