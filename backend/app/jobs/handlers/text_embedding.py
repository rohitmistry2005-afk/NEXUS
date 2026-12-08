"""Persistent background job handler for CPU text embedding & Qdrant indexing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingGenerationError,
    EmbeddingModelUnavailableError,
    JobCancellationError,
    SourceFileMissingError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext
from backend.app.database.models.audio_asset import AudioAsset, AudioTranscript
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    EmbeddingModelRepository,
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.vector.qdrant_store import QdrantLocalVectorStore, deterministic_qdrant_point_id

logger = get_logger("jobs.text_embedding")


class TextEmbeddingJobHandler:
    """Embeds committed source chunks on CPU and publishes versioned Qdrant vectors."""

    job_type = "text_embedding"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._db = db
        self._settings = settings
        self._encoder = text_encoder
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._chunk_repo = ChunkRepository()
        self._model_repo = EmbeddingModelRepository()
        self._state_repo = SourceIndexStateRepository()
        self._vec_repo = VectorReferenceRepository()
        self._lifecycle = LifecycleService()

    def timeout_seconds(self, settings: Settings) -> int:
        return max(settings.default_job_timeout_seconds, 180)

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        chunk_count = max(1, int(payload.get("chunk_count") or 100))
        return max(2 * 1024 * 1024, chunk_count * 4 * 1024)

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        del storage_manager
        payload = job.payload_json or {}
        source_id = job.source_id or payload.get("source_id")
        if not source_id:
            raise ValidationError("text_embedding job requires source_id.")
        force_reindex = bool(payload.get("force_reindex", False))

        # Stage 1: Verify local embedding model artifacts before loading weights
        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"Local embedding model unavailable: {verification.reason}",
                details={"status": verification.status},
            )

        ctx.heartbeat()
        ctx.report_progress(5)

        # Stage 2: Load authoritative Source and committed Chunks from SQLite
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise SourceFileMissingError(f"Source '{source_id}' not found.")
            if source.knowledge_base_id != job.knowledge_base_id:
                raise ValidationError("Source does not belong to job knowledge_base_id.")
            if source.status not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}:
                raise SourceIntegrityError(
                    f"Source '{source_id}' must be READY or PARTIALLY_READY before embedding.",
                    details={"source_status": source.status},
                )
            if source.content_generation < 1 or source.chunk_count <= 0:
                raise EmbeddingGenerationError(
                    f"Source '{source_id}' has no committed chunks to embed.",
                    details={"content_generation": source.content_generation},
                )

            target_generation = source.content_generation
            kb_id = source.knowledge_base_id
            file_ext = (source.file_extension or "").lower().lstrip(".")

            chunks, total_chunks = self._chunk_repo.list_by_source(
                session,
                source_id=source_id,
                offset=0,
                limit=max(source.chunk_count, self._settings.max_chunks_per_source),
            )
            generation_chunks = [c for c in chunks if c.content_generation == target_generation]
            if not generation_chunks:
                if source.chunk_count == 0 and total_chunks == 0:
                    return {
                        "source_id": source_id,
                        "content_generation": target_generation,
                        "collection_name": self._vector_store.collection_name,
                        "embedded_chunks": 0,
                        "skipped": True,
                        "reason": "no_text_chunks",
                    }
                raise EmbeddingGenerationError(
                    "Committed chunks do not match current source content_generation.",
                    details={
                        "source_id": source_id,
                        "expected_generation": target_generation,
                        "found_chunks": total_chunks,
                    },
                )

            model_row = self._model_repo.get_or_create(
                session,
                model_name=self._settings.embedding_model_name,
                repo_id=self._settings.embedding_model_id,
                revision=self._settings.embedding_model_revision,
                model_version=self._settings.embedding_model_version,
                modality="text",
                dimension=self._settings.embedding_dimension,
                max_sequence_length=self._settings.embedding_max_sequence_length,
                pooling_mode="mean",
                normalized=True,
                weights_sha256=verification.model_weights_sha256,
                tokenizer_sha256=verification.tokenizer_sha256,
                status="AVAILABLE",
            )
            embedding_model_id = model_row.id

            state_row = self._state_repo.get_or_create(
                session,
                source_id=source_id,
                knowledge_base_id=kb_id,
                embedding_model_id=embedding_model_id,
                collection_name=self._vector_store.collection_name,
            )
            if (
                not force_reindex
                and state_row.index_status == "READY"
                and state_row.active_content_generation == target_generation
                and state_row.last_indexed_chunk_count == len(generation_chunks)
            ):
                published_refs = self._vec_repo.list_for_source(
                    session,
                    source_id,
                    content_generation=target_generation,
                    statuses=("PUBLISHED",),
                )
                if len(published_refs) == len(generation_chunks):
                    ctx.report_progress(100)
                    return {
                        "source_id": source_id,
                        "content_generation": target_generation,
                        "model_version": self._settings.embedding_model_version,
                        "collection_name": self._vector_store.collection_name,
                        "embedded_chunks": len(published_refs),
                        "skipped_idempotent": True,
                    }

            state_row.pending_content_generation = target_generation
            state_row.index_status = "INDEXING"
            state_row.last_error = None
            state_row.updated_at = datetime.now(UTC)

            self._lifecycle.record_event(
                session,
                source_id=source_id,
                knowledge_base_id=kb_id,
                content_generation=target_generation,
                event_type=LifecycleEventType.INDEX_CREATION_REQUESTED,
                payload={
                    "job_id": job.id,
                    "chunk_count": len(generation_chunks),
                    "model_version": self._settings.embedding_model_version,
                    "collection_name": self._vector_store.collection_name,
                },
            )

            # Register PENDING VectorReferences BEFORE Qdrant write for crash-safe tracking
            chunk_specs: list[dict[str, Any]] = []
            existing_refs = {
                r.qdrant_point_id: r
                for r in self._vec_repo.list_for_source(
                    session,
                    source_id,
                    content_generation=target_generation,
                )
            }
            new_ref_rows: list[dict[str, Any]] = []
            for c in generation_chunks:
                point_id = deterministic_qdrant_point_id(
                    self._settings.embedding_model_version,
                    source_id,
                    target_generation,
                    c.id,
                )
                chunk_specs.append(
                    {
                        "chunk_id": c.id,
                        "point_id": point_id,
                        "text": c.text,
                        "sequence_index": c.sequence_index,
                        "page_number": c.page_number,
                        "token_count": c.token_count,
                        "content_hash": c.content_hash,
                        "audio_asset_id": getattr(c, "audio_asset_id", None),
                        "audio_transcript_id": getattr(c, "audio_transcript_id", None),
                        "audio_start_ms": getattr(c, "audio_start_ms", None),
                        "audio_end_ms": getattr(c, "audio_end_ms", None),
                        "video_asset_id": getattr(c, "video_asset_id", None),
                        "video_frame_id": getattr(c, "video_frame_id", None),
                        "video_timestamp_ms": getattr(c, "video_timestamp_ms", None),
                        "language": (c.metadata_json or {}).get("language"),
                    }
                )
                if point_id in existing_refs:
                    existing_refs[point_id].index_status = "PENDING"
                else:
                    new_ref_rows.append(
                        {
                            "chunk_id": c.id,
                            "source_id": source_id,
                            "knowledge_base_id": kb_id,
                            "embedding_model_id": embedding_model_id,
                            "collection_name": self._vector_store.collection_name,
                            "qdrant_point_id": point_id,
                            "content_generation": target_generation,
                            "chunk_content_hash": c.content_hash,
                            "model_version": self._settings.embedding_model_version,
                            "dimension": self._settings.embedding_dimension,
                            "index_status": "PENDING",
                        }
                    )
            if new_ref_rows:
                self._vec_repo.create_batch(session, new_ref_rows)

        pending_point_ids = [item["point_id"] for item in chunk_specs]

        try:
            ctx.check_cancelled()
            ctx.report_progress(15)

            # Stage 3: Generate normalized CPU embeddings in bounded batches
            texts = [item["text"] for item in chunk_specs]

            def _progress_cb(done: int, total: int) -> None:
                ctx.heartbeat()
                pct = 15 + int((done / max(1, total)) * 60)
                ctx.report_progress(min(75, pct))

            def _cancel_cb() -> None:
                ctx.check_cancelled()
                cancel_rec, reason_code, reason_msg = resource_guard.should_cancel_heavy_jobs()
                if cancel_rec:
                    raise EmbeddingGenerationError(
                        f"Aborted embedding due to host pressure ({reason_code}): {reason_msg}",
                        retryable=True,
                    )

            matrix = self._encoder.encode_texts(
                texts,
                batch_size=self._settings.embedding_batch_size,
                progress_cb=_progress_cb,
                cancel_check=_cancel_cb,
            )

            ctx.check_cancelled()
            ctx.report_progress(80)

            # Stage 4: Upsert vectors into single-owner Qdrant collection
            qdrant_points: list[dict[str, Any]] = []
            for spec, vec in zip(chunk_specs, matrix, strict=True):
                pt_payload: dict[str, Any] = {
                    "chunk_id": spec["chunk_id"],
                    "source_id": source_id,
                    "knowledge_base_id": kb_id,
                    "content_generation": target_generation,
                    "model_version": self._settings.embedding_model_version,
                    "file_type": file_ext,
                    "chunk_index": spec["sequence_index"],
                    "page_number": spec["page_number"],
                    "token_count": spec["token_count"],
                    "chunk_content_hash": spec["content_hash"],
                }
                has_video = spec.get("video_asset_id") is not None
                has_audio = spec.get("audio_asset_id") is not None
                if has_video and has_audio:
                    pt_payload.update(
                        {
                            "record_type": "video_transcript",
                            "modality": "video_transcript",
                            "video_asset_id": spec["video_asset_id"],
                            "video_timestamp_ms": spec["video_timestamp_ms"],
                            "audio_asset_id": spec["audio_asset_id"],
                            "audio_transcript_id": spec["audio_transcript_id"],
                            "audio_start_ms": spec["audio_start_ms"],
                            "audio_end_ms": spec["audio_end_ms"],
                            "language": spec.get("language"),
                        }
                    )
                elif spec.get("video_asset_id") is not None:
                    pt_payload.update(
                        {
                            "record_type": "video_ocr",
                            "modality": "video_ocr",
                            "video_asset_id": spec["video_asset_id"],
                            "video_frame_id": spec["video_frame_id"],
                            "video_timestamp_ms": spec["video_timestamp_ms"],
                        }
                    )
                elif spec.get("audio_asset_id") is not None:
                    pt_payload.update(
                        {
                            "record_type": "audio_transcript",
                            "modality": "audio_transcript",
                            "audio_asset_id": spec["audio_asset_id"],
                            "audio_transcript_id": spec["audio_transcript_id"],
                            "audio_start_ms": spec["audio_start_ms"],
                            "audio_end_ms": spec["audio_end_ms"],
                            "language": spec.get("language"),
                        }
                    )
                qdrant_points.append(
                    {
                        "id": spec["point_id"],
                        "vector": vec.tolist(),
                        "payload": pt_payload,
                    }
                )

            self._vector_store.upsert_points(qdrant_points)
            ctx.report_progress(90)

            # Stage 5: Commit PUBLISHED state in SQLite and invalidate prior generations
            stale_point_ids: list[str] = []
            with self._db.session_scope() as session:
                self._vec_repo.mark_published(
                    session,
                    source_id=source_id,
                    content_generation=target_generation,
                    collection_name=self._vector_store.collection_name,
                )
                stale_point_ids = self._vec_repo.mark_stale_generations(
                    session,
                    source_id=source_id,
                    active_generation=target_generation,
                    collection_name=self._vector_store.collection_name,
                )
                if stale_point_ids:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.VECTOR_DELETION_REQUESTED,
                        payload={
                            "point_ids": stale_point_ids,
                            "reason": "superseded_generation",
                        },
                    )

                state_row = self._state_repo.get_or_create(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    embedding_model_id=embedding_model_id,
                    collection_name=self._vector_store.collection_name,
                )
                now = datetime.now(UTC)
                state_row.active_content_generation = target_generation
                state_row.pending_content_generation = None
                state_row.last_indexed_chunk_count = len(chunk_specs)
                state_row.index_status = "READY"
                state_row.last_error = None
                state_row.last_indexed_at = now
                state_row.updated_at = now

                # Update AudioAsset / AudioTranscript status cleanly to INDEXED when audio embedded
                if any(s.get("audio_asset_id") for s in chunk_specs):
                    asset_ids = {
                        s["audio_asset_id"] for s in chunk_specs if s.get("audio_asset_id")
                    }
                    for aid in asset_ids:
                        a_row = session.get(AudioAsset, aid)
                        if a_row is not None and a_row.processing_status not in (
                            "STALE",
                            "DELETING",
                        ):
                            a_row.processing_status = "INDEXED"
                            a_row.updated_at = now
                    tr_ids = {
                        s["audio_transcript_id"]
                        for s in chunk_specs
                        if s.get("audio_transcript_id")
                    }
                    for tid in tr_ids:
                        t_row = session.get(AudioTranscript, tid)
                        if t_row is not None and t_row.status not in ("STALE", "DELETING"):
                            t_row.status = "INDEXED"
                            t_row.updated_at = now

                source_chunks_all, _ = self._chunk_repo.list_by_source(
                    session, source_id=source_id, limit=50_000
                )
                target_chunks = [
                    c for c in source_chunks_all if c.content_generation == target_generation
                ]
                LexicalRepository().upsert_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    chunks=target_chunks,
                )

                self._lifecycle.record_event(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    event_type=LifecycleEventType.INDEX_PUBLISHED,
                    payload={
                        "job_id": job.id,
                        "point_count": len(chunk_specs),
                        "collection_name": self._vector_store.collection_name,
                        "model_version": self._settings.embedding_model_version,
                    },
                )

            # Best-effort immediate cleanup of superseded generation vectors in Qdrant
            if stale_point_ids:
                try:
                    self._vector_store.delete_points(stale_point_ids)
                    with self._db.session_scope() as session:
                        self._vec_repo.delete_by_point_ids(
                            session,
                            collection_name=self._vector_store.collection_name,
                            point_ids=stale_point_ids,
                        )
                except Exception as exc:
                    logger.warning(
                        "Superseded Qdrant vector cleanup deferred to outbox reconciliation",
                        extra={"extra_fields": {"source_id": source_id, "error": str(exc)}},
                    )

            ctx.report_progress(98)
            return {
                "source_id": source_id,
                "content_generation": target_generation,
                "model_version": self._settings.embedding_model_version,
                "collection_name": self._vector_store.collection_name,
                "embedded_chunks": len(chunk_specs),
                "dimension": self._settings.embedding_dimension,
                "stale_vectors_cleaned": len(stale_point_ids),
            }

        except JobCancellationError as exc:
            self._rollback_pending_indexing(
                source_id=source_id,
                kb_id=kb_id,
                embedding_model_id=embedding_model_id,
                target_generation=target_generation,
                pending_point_ids=pending_point_ids,
                error_msg=str(exc),
            )
            raise
        except Exception as exc:
            self._rollback_pending_indexing(
                source_id=source_id,
                kb_id=kb_id,
                embedding_model_id=embedding_model_id,
                target_generation=target_generation,
                pending_point_ids=pending_point_ids,
                error_msg=str(exc),
            )
            raise

    def _rollback_pending_indexing(
        self,
        *,
        source_id: str,
        kb_id: str,
        embedding_model_id: str,
        target_generation: int,
        pending_point_ids: list[str],
        error_msg: str,
    ) -> None:
        try:
            if pending_point_ids:
                self._vector_store.delete_points(pending_point_ids)
        except Exception as exc:
            logger.warning(
                "Pending Qdrant rollback cleanup deferred to reconciliation",
                extra={"extra_fields": {"source_id": source_id, "error": str(exc)}},
            )

        with self._db.session_scope() as session:
            self._vec_repo.delete_by_point_ids(
                session,
                collection_name=self._vector_store.collection_name,
                point_ids=pending_point_ids,
            )
            state_row = self._state_repo.get_for_source(
                session,
                source_id=source_id,
                embedding_model_id=embedding_model_id,
                collection_name=self._vector_store.collection_name,
            )
            if state_row is not None:
                state_row.pending_content_generation = None
                if state_row.active_content_generation > 0:
                    state_row.index_status = (
                        "READY"
                        if state_row.active_content_generation == target_generation
                        else "STALE"
                    )
                else:
                    state_row.index_status = "FAILED"
                state_row.last_error = error_msg[:1500]
                state_row.updated_at = datetime.now(UTC)
            self._lifecycle.record_event(
                session,
                source_id=source_id,
                knowledge_base_id=kb_id,
                content_generation=target_generation,
                event_type=LifecycleEventType.INDEX_INVALIDATED,
                payload={"error": error_msg[:500], "rolled_back": True},
            )
