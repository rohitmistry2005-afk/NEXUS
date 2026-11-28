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
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService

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
    ) -> None:
        self._db = db
        self._storage = storage_manager
        self._kb_repo = kb_repo or KnowledgeRepository()
        self._source_repo = source_repo or SourceRepository()
        self._job_repo = job_repo or JobRepository()
        self._content_repo = content_repo or ContentRepository()
        self._chunk_repo = chunk_repo or ChunkRepository()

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
        normalized_rel = (
            Path("uploads") / resolved_target.relative_to(uploads_root)
        ).as_posix()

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

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is not None:
                prev_gen = source.content_generation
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
