"""Persistent background job handler for explicit Phase 8 audio transcription & re-transcription."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.audio.audio_asset_manager import AudioAssetManager
from backend.app.audio.contracts import SUPPORTED_AUDIO_EXTENSIONS
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioModelUnavailableError,
    JobCancellationError,
    SourceFileMissingError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext
from backend.app.database.models.chunk import Chunk, ChunkContentUnit
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_builder import GraphBuilder
from backend.app.ingestion.chunking import TokenAwareChunker
from backend.app.ingestion.contracts import SourceStatus, validate_source_transition
from backend.app.ingestion.lifecycle import (
    LifecycleEventType,
    LifecycleService,
    compute_chunking_config_hash,
    deterministic_chunk_id,
)
from backend.app.ingestion.tokenizer_manager import TokenizerManager


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(262144):
            h.update(chunk)
    return h.hexdigest()


class AudioTranscriptionJobHandler:
    """Executes Whisper Tiny speech recognition and prepares MiniLM-compatible transcript chunks."""

    job_type = "audio_transcription"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        model_manager: ModelManager,
    ) -> None:
        self._db = db
        self._settings = settings
        self._model_manager = model_manager
        self._tokenizer = TokenizerManager(settings, allow_fallback=False)
        self._source_repo = SourceRepository()
        self._content_repo = ContentRepository()
        self._chunk_repo = ChunkRepository()
        self._citation_repo = CitationRepository()
        self._vec_repo = VectorReferenceRepository()
        self._state_repo = SourceIndexStateRepository()
        self._lifecycle = LifecycleService()

    def timeout_seconds(self, settings: Settings) -> int:
        return max(settings.default_job_timeout_seconds, 300)

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        sz = int(payload.get("file_size_bytes") or 0)
        return max(8 * 1024 * 1024, sz * 2)

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        del resource_guard
        if not job.source_id:
            raise ValidationError("audio_transcription job requires source_id.")
        if not self._settings.audio_enabled:
            raise AudioModelUnavailableError(
                "Audio transcription is disabled because NEXUS_AUDIO_ENABLED=false."
            )

        payload = job.payload_json or {}
        source_id = job.source_id
        requested_language = payload.get("language")
        storage_manager.register_active_job(job.id)
        try:
            ctx.heartbeat()
            ctx.report_progress(5)

            with self._db.session_scope() as session:
                source = self._source_repo.get_by_id(session, source_id)
                if source is None:
                    raise SourceFileMissingError(f"Source '{source_id}' not found.")
                if not source.storage_verified or source.source_origin != "UPLOADED":
                    raise SourceIntegrityError("Source lacks verified uploaded audio file.")
                if source.file_extension.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                    raise ValidationError(
                        f"Source '{source.original_filename}' is not a supported audio format."
                    )
                prev_status = SourceStatus(source.status)
                target_generation = int(source.content_generation + 1)
                if prev_status != SourceStatus.PROCESSING:
                    validate_source_transition(prev_status, SourceStatus.PROCESSING)
                    source.status = SourceStatus.PROCESSING.value
                    source.error_message = None
                    source.updated_at = datetime.now(UTC)

                rel_uploads = source.relative_storage_path.removeprefix("uploads/")
                source_rel_path = source.relative_storage_path
                source_filename = source.original_filename
                expected_hash = source.content_hash
                kb_id = source.knowledge_base_id

            file_path = storage_manager.resolve_storage_path("uploads", rel_uploads)
            if not file_path.is_file():
                raise SourceFileMissingError("Uploaded audio file missing on disk.")
            actual_hash = _sha256_file(file_path)
            if expected_hash and actual_hash != expected_hash:
                raise SourceIntegrityError("Audio file SHA-256 verification failed.")

            self._tokenizer.ensure_loaded()
            tok_manifest = self._tokenizer.get_manifest()
            tok_checksum = tok_manifest.actual_checksum if tok_manifest else "fallback"

            ctx.report_progress(15)
            cancel_ev = getattr(ctx.cancellation_token, "_event", None)
            audio_mgr = AudioAssetManager(self._settings)
            audio_meta, tr_out = audio_mgr.run_whisper_transcription(
                file_path=file_path,
                original_filename=source_filename,
                model_manager=self._model_manager,
                requested_language=requested_language,
                cancel_event=cancel_ev,
            )
            ctx.check_cancelled()
            ctx.report_progress(65)

            # Convert transcription segments into deterministic ExtractedContentUnits & Chunks
            tr_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:audio_tr:{source_id}:gen:{target_generation}",
                )
            )
            asset_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:audio_asset:{source_id}:gen:{target_generation}",
                )
            )
            from backend.app.ingestion.contracts import ExtractedContentUnit

            units: list[ExtractedContentUnit] = []
            for seg in tr_out.segments:
                seg_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:audio_seg:{tr_id}:{seg.segment_index}",
                    )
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
                            "model_id": tr_out.model_id,
                            "model_revision": tr_out.model_revision,
                            "timing_provenance": seg.timing_metadata.get(
                                "timing_provenance", "whisper_segment_timestamps"
                            ),
                        },
                        extraction_status="COMPLETE",
                        processor_version="whisper-tiny-1.0",
                    )
                )

            chunker = TokenAwareChunker(self._settings, self._tokenizer)
            chunk_records = chunker.chunk_units(units, cancellation_check=ctx.heartbeat)
            cfg_hash = compute_chunking_config_hash(
                target_tokens=self._settings.chunk_target_tokens,
                overlap_tokens=self._settings.chunk_overlap_tokens,
                strategy=chunker.strategy_name,
                chunking_version=chunker.chunking_version,
                tokenizer_identifier=self._tokenizer.identifier,
                tokenizer_revision=self._tokenizer.full_revision,
                tokenizer_checksum=tok_checksum,
            )
            ctx.report_progress(85)

            unit_models = [
                ContentUnit(
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    unit_type=u.unit_type,
                    sequence_index=u.sequence_index,
                    raw_text=u.raw_text,
                    normalized_text=u.normalized_text,
                    page_number=None,
                    paragraph_index=u.paragraph_index,
                    line_start=None,
                    line_end=None,
                    heading_path_json=u.heading_path,
                    bounding_box_json=None,
                    audio_segment_id=u.metadata.get("audio_segment_id"),
                    audio_start_ms=u.metadata.get("audio_start_ms"),
                    audio_end_ms=u.metadata.get("audio_end_ms"),
                    metadata_json=u.metadata,
                    extraction_status=u.extraction_status,
                    processor_version=u.processor_version,
                    content_generation=target_generation,
                )
                for u in units
            ]

            with self._db.session_scope() as session:
                existing_refs = self._vec_repo.list_for_source(session, source_id)
                stale_point_ids = [r.qdrant_point_id for r in existing_refs if r.qdrant_point_id]
                self._state_repo.mark_invalidated_for_source(session, source_id)
                if stale_point_ids:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.VECTOR_DELETION_REQUESTED,
                        payload={"point_ids": stale_point_ids, "reason": "audio_retranscribed"},
                    )

                audio_mgr.persist_audio_transcription(
                    session,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    content_generation=target_generation,
                    original_storage_reference=source_rel_path,
                    original_file_hash=actual_hash,
                    metadata=audio_meta,
                    transcription=tr_out,
                )
                seq_to_unit_id = self._content_repo.replace_for_source(
                    session, source_id=source_id, units=unit_models
                )
                chunk_models: list[Chunk] = []
                for cr in chunk_records:
                    det_chunk_id = deterministic_chunk_id(
                        source_id=source_id,
                        content_generation=target_generation,
                        sequence_index=cr.sequence_index,
                        content_hash=cr.content_hash,
                    )
                    chunk_models.append(
                        Chunk(
                            id=det_chunk_id,
                            source_id=source_id,
                            knowledge_base_id=kb_id,
                            primary_content_unit_id=(
                                seq_to_unit_id.get(cr.primary_unit_sequence)
                                if cr.primary_unit_sequence is not None
                                else None
                            ),
                            sequence_index=cr.sequence_index,
                            text=cr.text,
                            token_count=cr.token_count,
                            tokenizer_identifier=cr.tokenizer_identifier,
                            tokenizer_version=cr.tokenizer_version,
                            tokenizer_checksum=tok_checksum,
                            content_generation=target_generation,
                            chunking_strategy=cr.chunking_strategy,
                            chunking_version=cr.chunking_version,
                            normalized_start_offset=cr.normalized_start_offset,
                            normalized_end_offset=cr.normalized_end_offset,
                            content_hash=cr.content_hash,
                            page_number=None,
                            audio_asset_id=cr.metadata.get("audio_asset_id"),
                            audio_transcript_id=cr.metadata.get("audio_transcript_id"),
                            audio_start_ms=cr.metadata.get("audio_start_ms"),
                            audio_end_ms=cr.metadata.get("audio_end_ms"),
                            heading_path_json=cr.heading_path,
                            metadata_json=cr.metadata,
                        )
                    )
                self._chunk_repo.replace_for_source(
                    session, source_id=source_id, chunks=chunk_models, links=[]
                )
                for chunk_obj, cr in zip(chunk_models, chunk_records, strict=True):
                    for pos, unit_seq in enumerate(cr.contributing_unit_sequences):
                        uid = seq_to_unit_id.get(unit_seq)
                        if uid is not None:
                            session.add(
                                ChunkContentUnit(
                                    chunk_id=chunk_obj.id,
                                    content_unit_id=uid,
                                    position_order=pos,
                                )
                            )

                LexicalRepository().upsert_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    chunks=chunk_models,
                )
                GraphBuilder(self._settings).index_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    chunks=chunk_models,
                )

                final_status = (
                    SourceStatus.PARTIALLY_READY
                    if tr_out.processing_completeness == "PARTIAL"
                    else SourceStatus.READY
                )
                src_row = self._source_repo.get_by_id(session, source_id)
                if src_row is not None:
                    now = datetime.now(UTC)
                    src_row.status = final_status.value
                    src_row.content_generation = target_generation
                    src_row.chunking_config_hash = cfg_hash
                    src_row.content_unit_count = len(unit_models)
                    src_row.chunk_count = len(chunk_models)
                    src_row.extracted_text_bytes = sum(
                        len(u.normalized_text.encode("utf-8")) for u in units
                    )
                    src_row.extraction_completeness = (
                        "PARTIAL" if tr_out.processing_completeness == "PARTIAL" else "COMPLETE"
                    )
                    src_row.processing_warnings_json = tr_out.warnings or None
                    src_row.processed_at = now
                    src_row.error_message = None
                    src_row.updated_at = now
                    self._citation_repo.mark_stale_for_source(
                        session, source_id=source_id, active_generation=target_generation
                    )
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.CONTENT_GENERATION_COMMITTED,
                        payload={
                            "source_status": final_status.value,
                            "audio_asset_id": asset_id,
                            "segment_count": len(tr_out.segments),
                            "chunk_count": len(chunk_models),
                        },
                    )

            ctx.report_progress(100)
            return {
                "source_id": source_id,
                "audio_asset_id": asset_id,
                "transcript_id": tr_id,
                "content_generation": target_generation,
                "segment_count": len(tr_out.segments),
                "chunk_count": len(chunk_records),
                "detected_language": tr_out.detected_language,
                "transcription_status": tr_out.status,
            }
        except JobCancellationError as exc:
            with self._db.session_scope() as session:
                src_row = self._source_repo.get_by_id(session, source_id)
                if src_row is not None and src_row.status == SourceStatus.PROCESSING.value:
                    src_row.status = SourceStatus.CANCELLED.value
                    src_row.error_message = str(exc)
            raise
        except Exception as exc:
            with self._db.session_scope() as session:
                src_row = self._source_repo.get_by_id(session, source_id)
                if src_row is not None and src_row.status == SourceStatus.PROCESSING.value:
                    src_row.status = SourceStatus.FAILED.value
                    src_row.error_message = str(exc)
            raise
        finally:
            storage_manager.unregister_active_job(job.id)
