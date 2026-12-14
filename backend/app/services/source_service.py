"""Business logic for Source metadata registration and safe document deletion."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError

from backend.app.core.exceptions import (
    EntityNotFoundError,
    ServiceConflictError,
    UnsafeStoragePathError,
)
from backend.app.core.logging import get_logger
from backend.app.core.security import sanitize_filename
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.source import Source
from backend.app.database.repositories.audio_repository import AudioRepository
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.lifecycle_repository import LifecycleRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.repositories.video_repository import VideoRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.visual_asset_manager import VisualAssetManager

logger = get_logger("source_service")


class SourceService:
    """Manages source metadata records, verified upload lifecycle, and safe deletion."""

    def __init__(
        self,
        db: DatabaseManager,
        storage_manager: StorageManager,
        kb_repo: KnowledgeRepository | None = None,
        source_repo: SourceRepository | None = None,
        job_repo: JobRepository | None = None,
        content_repo: ContentRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
        vector_store: QdrantLocalVectorStore | None = None,
    ) -> None:
        self._db = db
        self._storage = storage_manager
        self._kb_repo = kb_repo or KnowledgeRepository()
        self._source_repo = source_repo or SourceRepository()
        self._job_repo = job_repo or JobRepository()
        self._content_repo = content_repo or ContentRepository()
        self._chunk_repo = chunk_repo or ChunkRepository()
        self._vector_store = vector_store
        self._vec_repo = VectorReferenceRepository()
        self._state_repo = SourceIndexStateRepository()
        self._visual_repo = VisualAssetRepository()
        self._structured_repo = StructuredRepository()
        self._lifecycle_repo = LifecycleRepository()
        self._citation_repo = CitationRepository()

    def register(
        self,
        *,
        knowledge_base_id: str,
        original_filename: str,
        relative_storage_path: str,
        media_type: str,
        file_size_bytes: int = 0,
        content_hash: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Source:
        # Validate relative path strictly inside project-controlled uploads storage
        resolved_target = self._storage.resolve_storage_path("uploads", relative_storage_path)
        uploads_root = self._storage.settings.resolved_uploads_dir.resolve()
        normalized_rel = (Path("uploads") / resolved_target.relative_to(uploads_root)).as_posix()

        safe_stored_name = sanitize_filename(original_filename)
        ext = Path(original_filename).suffix.lower()[:32]

        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, knowledge_base_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )

            if content_hash:
                duplicate = self._source_repo.get_by_kb_and_hash(
                    session, knowledge_base_id, content_hash
                )
                if duplicate is not None:
                    raise ServiceConflictError(
                        "A source with the same content_hash already exists in this "
                        "knowledge base.",
                        details={
                            "knowledge_base_id": knowledge_base_id,
                            "existing_source_id": duplicate.id,
                        },
                    )

            try:
                return self._source_repo.create(
                    session,
                    knowledge_base_id=knowledge_base_id,
                    original_filename=original_filename,
                    stored_filename=safe_stored_name,
                    relative_storage_path=normalized_rel,
                    media_type=media_type,
                    file_extension=ext,
                    file_size_bytes=file_size_bytes,
                    content_hash=content_hash,
                    status=SourceStatus.METADATA_ONLY.value,
                    storage_verified=False,
                    source_origin="METADATA_ONLY",
                    metadata_json={
                        **(metadata_json or {}),
                        "unverified_caller_metadata": True,
                    },
                )
            except IntegrityError as exc:
                raise ServiceConflictError(
                    "Duplicate source registration conflict.",
                    details={"knowledge_base_id": knowledge_base_id},
                ) from exc

    def get(self, source_id: str) -> Source:
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            return source

    def resolve_media_file(self, source_id: str) -> tuple[Path, str, str]:
        """Resolve a verified uploaded audio/video source file strictly inside uploads storage."""
        source = self.get(source_id)
        if not (source.media_type.startswith("audio/") or source.media_type.startswith("video/")):
            raise ServiceConflictError(
                "Direct media streaming is supported only for audio and video sources.",
                details={"source_id": source_id, "media_type": source.media_type},
            )
        if not (source.storage_verified and source.source_origin == "UPLOADED"):
            raise EntityNotFoundError(
                f"Uploaded media binary for source '{source_id}' is unavailable.",
                details={"source_id": source_id},
            )
        expected_prefix = f"uploads/{source.knowledge_base_id}/{source.id}/"
        if not source.relative_storage_path.startswith(expected_prefix):
            raise UnsafeStoragePathError(
                "Source storage path violates KB/source isolation.",
                details={"source_id": source_id},
            )
        rel_under_uploads = source.relative_storage_path.removeprefix("uploads/")
        target_file = self._storage.resolve_storage_path("uploads", rel_under_uploads)
        if not target_file.is_file():
            raise EntityNotFoundError(
                f"Media file for source '{source_id}' could not be located on disk.",
                details={"source_id": source_id},
            )
        return target_file, source.media_type, source.stored_filename

    def list(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        knowledge_base_id: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Source], int]:
        with self._db.session_scope() as session:
            return self._source_repo.list_paginated(
                session,
                offset=offset,
                limit=limit,
                knowledge_base_id=knowledge_base_id,
                status=status,
            )

    def delete(self, source_id: str) -> None:
        """Safely delete source records and verified uploaded files when no jobs are active."""
        rel_to_delete: str | None = None
        is_verified_upload = False
        kb_id = ""

        vec_outbox_id: str | None = None
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )

            active_jobs = self._job_repo.count_active_for_source(session, source_id)
            if active_jobs > 0:
                raise ServiceConflictError(
                    "Cannot delete source while active jobs are pending, queued, or running.",
                    details={"source_id": source_id, "active_jobs": active_jobs},
                )

            is_verified_upload = bool(
                source.storage_verified and source.source_origin == "UPLOADED"
            )
            rel_to_delete = source.relative_storage_path
            kb_id = source.knowledge_base_id
            prev_gen = source.content_generation
            point_ids = self._vec_repo.mark_all_invalidated_for_source(session, source_id)
            old_tables, _ = self._structured_repo.list_tables_for_source(
                session, source_id=source_id, exclude_stale=False, limit=200
            )
            for tbl in old_tables:
                if tbl.vector_point_id and tbl.vector_point_id not in point_ids:
                    point_ids.append(tbl.vector_point_id)
            self._structured_repo.mark_stale_for_source(session, source_id=source_id)
            audio_stale_count = AudioRepository().mark_stale_for_source(
                session, source_id=source_id
            )
            video_stale_count = VideoRepository().mark_prior_generations_stale(
                session, source_id=source_id, keep_generation=prev_gen + 1
            )
            visual_point_ids = self._visual_repo.mark_vector_refs_stale(
                session, source_id=source_id, exclude_generation=None
            )
            self._visual_repo.mark_stale_for_source(session, source_id=source_id)
            for idx_state in self._state_repo.list_by_source(session, source_id):
                idx_state.index_status = "DELETING"
                idx_state.updated_at = datetime.now(UTC)

            LexicalRepository().mark_stale_for_source(
                session, source_id=source_id, status="DELETING"
            )

            # Mark DELETING tombstone and persist outbox event before filesystem operations
            source.status = SourceStatus.DELETING.value
            source.updated_at = datetime.now(UTC)
            LifecycleService().record_event(
                session,
                source_id=source.id,
                knowledge_base_id=kb_id,
                content_generation=prev_gen,
                event_type=LifecycleEventType.SOURCE_DELETION_REQUESTED,
                payload={"storage_verified": is_verified_upload},
            )
            if point_ids:
                vec_evt = LifecycleService().record_event(
                    session,
                    source_id=source.id,
                    knowledge_base_id=kb_id,
                    content_generation=prev_gen,
                    event_type=LifecycleEventType.VECTOR_DELETION_REQUESTED,
                    payload={
                        "deleted_source_id": source.id,
                        "point_ids": point_ids,
                        "delete_all_for_source": True,
                    },
                )
                vec_outbox_id = vec_evt.id
                if audio_stale_count > 0:
                    LifecycleService().record_event(
                        session,
                        source_id=source.id,
                        knowledge_base_id=kb_id,
                        content_generation=prev_gen,
                        event_type=LifecycleEventType.AUDIO_VECTOR_DELETION_REQUESTED,
                        payload={
                            "collection_name": self._storage.settings.qdrant_collection_name,
                            "deleted_source_id": source.id,
                            "point_ids": point_ids,
                            "delete_all_for_source": True,
                        },
                    )
            if visual_point_ids:
                evt_type = (
                    LifecycleEventType.VIDEO_VECTOR_DELETION_REQUESTED
                    if video_stale_count > 0
                    else LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED
                )
                LifecycleService().record_event(
                    session,
                    source_id=source.id,
                    knowledge_base_id=kb_id,
                    content_generation=prev_gen,
                    event_type=evt_type,
                    payload={
                        "collection_name": self._storage.settings.qdrant_visual_collection_name,
                        "deleted_source_id": source.id,
                        "point_ids": visual_point_ids,
                        "delete_all_for_source": True,
                    },
                )

        # Delete physical uploaded file ONLY for server-verified uploads inside <kb_id>/<source_id>/
        if is_verified_upload and rel_to_delete:
            expected_prefix = f"uploads/{kb_id}/{source_id}/"
            if rel_to_delete.startswith(expected_prefix):
                rel_under_uploads = rel_to_delete.removeprefix("uploads/")
                try:
                    target_file = self._storage.resolve_storage_path("uploads", rel_under_uploads)
                    if target_file.exists():
                        target_file.unlink()
                    parent_dir = target_file.parent
                    if parent_dir.exists() and parent_dir.name == source_id:
                        shutil.rmtree(parent_dir, ignore_errors=False)
                except (OSError, UnsafeStoragePathError) as exc:
                    logger.warning(
                        "Source physical deletion deferred due to filesystem lock/error",
                        extra={"extra_fields": {"source_id": source_id, "error": str(exc)}},
                    )
                    with self._db.session_scope() as session:
                        src = self._source_repo.get_by_id(session, source_id)
                        if src is not None:
                            src.error_message = f"Pending physical file cleanup: {exc}"
                            src.updated_at = datetime.now(UTC)
                    raise ServiceConflictError(
                        "Failed to remove uploaded file from storage; deletion marked retryable.",
                        details={"source_id": source_id},
                    ) from exc

        VisualAssetManager(self._storage.settings).cleanup_source_files(kb_id, source_id)
        for media_dir in (
            self._storage.settings.resolved_processed_dir / "audio" / kb_id / source_id,
            self._storage.settings.resolved_tmp_dir / "audio" / source_id,
            self._storage.settings.resolved_processed_dir / "video" / kb_id / source_id,
            self._storage.settings.resolved_tmp_dir / "video" / source_id,
        ):
            if media_dir.exists() and media_dir.is_dir():
                shutil.rmtree(media_dir, ignore_errors=True)

        vector_cleaned = False
        visual_cleaned = False
        if self._vector_store is not None:
            try:
                if point_ids:
                    self._vector_store.delete_points(point_ids)
                self._vector_store.delete_by_source(source_id)
                vector_cleaned = True
            except Exception as exc:
                logger.warning(
                    "Vector cleanup deferred to outbox reconciliation during source deletion",
                    extra={"extra_fields": {"source_id": source_id, "error": str(exc)}},
                )
            try:
                vis_col = self._storage.settings.qdrant_visual_collection_name
                if visual_point_ids:
                    self._vector_store.delete_points(visual_point_ids, collection_name=vis_col)
                self._vector_store.delete_by_source(source_id, collection_name=vis_col)
                visual_cleaned = True
            except Exception as exc:
                logger.warning(
                    "Visual vector cleanup deferred to outbox reconciliation during deletion",
                    extra={"extra_fields": {"source_id": source_id, "error": str(exc)}},
                )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is not None:
                prev_gen = source.content_generation
                if vector_cleaned:
                    if point_ids:
                        self._vec_repo.delete_by_point_ids(
                            session,
                            collection_name=self._vector_store.collection_name,  # type: ignore[union-attr]
                            point_ids=point_ids,
                        )
                    for pending_evt in self._lifecycle_repo.list_pending(session, limit=200):
                        if pending_evt.id == vec_outbox_id or (
                            pending_evt.source_id == source_id
                            and pending_evt.event_type
                            in (
                                LifecycleEventType.VECTOR_DELETION_REQUESTED.value,
                                LifecycleEventType.AUDIO_VECTOR_DELETION_REQUESTED.value,
                            )
                        ):
                            self._lifecycle_repo.mark_completed(session, pending_evt)
                    if point_ids:
                        LifecycleService().record_event(
                            session,
                            source_id=None,
                            knowledge_base_id=kb_id,
                            content_generation=prev_gen,
                            event_type=LifecycleEventType.VECTOR_CLEANUP_COMPLETED,
                            payload={"deleted_source_id": source_id, "point_count": len(point_ids)},
                            status="COMPLETED",
                        )
                if visual_cleaned and visual_point_ids:
                    for pending_evt in self._lifecycle_repo.list_pending(session, limit=200):
                        if (
                            pending_evt.event_type
                            in (
                                LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED.value,
                                LifecycleEventType.VIDEO_VECTOR_DELETION_REQUESTED.value,
                            )
                            and pending_evt.source_id == source_id
                        ):
                            self._lifecycle_repo.mark_completed(session, pending_evt)
                self._citation_repo.purge_for_deleted_source(session, source_id)
                GraphRepository().delete_for_source(session, source_id)
                LexicalRepository().delete_for_source(session, source_id)
                self._chunk_repo.delete_for_source(session, source_id)
                self._content_repo.delete_for_source(session, source_id)
                self._job_repo.delete_terminal_for_source(session, source_id)
                self._source_repo.delete(session, source)
                LifecycleService().record_event(
                    session,
                    source_id=None,
                    knowledge_base_id=kb_id,
                    content_generation=prev_gen,
                    event_type=LifecycleEventType.SOURCE_DELETION_COMPLETED,
                    payload={"deleted_source_id": source_id},
                )

        self._storage.invalidate_cache()
