"""Service orchestrating document upload, ingestion queuing, and safe reprocessing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import UploadFile

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ActiveIngestionConflictError,
    EntityNotFoundError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.models.source import Source
from backend.app.database.repositories.job_repository import ACTIVE_JOB_STATUSES, JobRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus, validate_source_transition
from backend.app.ingestion.upload_manager import UploadManager
from backend.app.jobs.dispatcher import JobDispatcher
from backend.app.jobs.queue import JobStatus, PersistentJobQueue


class IngestionService:
    """Coordinates document uploads, ingestion job creation, and reprocessing."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        upload_manager: UploadManager,
        queue: PersistentJobQueue,
        dispatcher: JobDispatcher,
        resource_guard: ResourceGuard,
        source_repo: SourceRepository | None = None,
        job_repo: JobRepository | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._upload_manager = upload_manager
        self._queue = queue
        self._dispatcher = dispatcher
        self._guard = resource_guard
        self._source_repo = source_repo or SourceRepository()
        self._job_repo = job_repo or JobRepository()

    def upload_document(
        self,
        *,
        knowledge_base_id: str,
        upload_file: UploadFile,
        auto_ingest: bool = False,
        declared_content_length: int | None = None,
    ) -> tuple[Source, IngestionJob | None, list[str]]:
        outcome = self._upload_manager.handle_upload(
            knowledge_base_id=knowledge_base_id,
            upload_file=upload_file,
            declared_content_length=declared_content_length,
        )
        job: IngestionJob | None = None
        if auto_ingest:
            job = self.queue_ingestion(source_id=outcome.source.id, priority=5)
            with self._db.session_scope() as session:
                refreshed = self._source_repo.get_by_id(session, outcome.source.id)
                if refreshed is not None:
                    return refreshed, job, outcome.warnings
        return outcome.source, job, outcome.warnings

    def queue_ingestion(
        self,
        *,
        source_id: str,
        priority: int = 5,
        reprocess: bool = False,
    ) -> IngestionJob:
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            if not source.storage_verified or source.source_origin != "UPLOADED":
                raise SourceIntegrityError(
                    "Metadata-only source cannot be ingested without a verified uploaded file.",
                    details={"source_id": source_id, "status": source.status},
                )

            active_count = self._job_repo.count_active_for_source(session, source_id)
            if active_count > 0:
                raise ActiveIngestionConflictError(
                    "An active ingestion job is already pending, queued, or running "
                    "for this source.",
                    details={"source_id": source_id, "active_jobs": active_count},
                )

            current_status = SourceStatus(source.status)
            if (
                current_status in (SourceStatus.READY, SourceStatus.PARTIALLY_READY)
                and not reprocess
            ):
                raise ActiveIngestionConflictError(
                    "Source has already been processed; use /reprocess to reprocess explicitly.",
                    details={"source_id": source_id, "status": source.status},
                )
            if current_status == SourceStatus.DELETING:
                raise ActiveIngestionConflictError(
                    "Source is marked for deletion.",
                    details={"source_id": source_id},
                )

            kb_id = source.knowledge_base_id
            file_size = source.file_size_bytes

        # Estimate peak storage; reprocessing must accommodate staged replacement
        est_peak = max(1024 * 1024, min(file_size * (4 if reprocess else 3), 50 * 1024 * 1024))
        self._guard.admit_job(
            job_id="pre-ingestion",
            estimated_peak_storage_bytes=est_peak,
            is_heavy=True,
            is_storage_intensive=True,
            check_concurrency=False,
            reserve_storage=False,
        )

        # Transition source to QUEUED and create persistent job
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            validate_source_transition(SourceStatus(source.status), SourceStatus.QUEUED)
            source.status = SourceStatus.QUEUED.value
            source.error_message = None
            source.updated_at = datetime.now(UTC)

        job = self._queue.create_job(
            knowledge_base_id=kb_id,
            source_id=source_id,
            job_type="document_ingestion",
            priority=priority,
            payload={"file_size_bytes": file_size, "reprocess": reprocess},
            max_attempts=self._settings.default_max_job_attempts,
            initial_status=JobStatus.QUEUED,
        )
        self._dispatcher.notify()
        return job

    def get_processing_status(self, source_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            jobs, _ = self._job_repo.list_paginated(
                session,
                offset=0,
                limit=1,
                source_id=source_id,
                job_type="document_ingestion",
            )
            latest_job = jobs[0] if jobs else None
            return {
                "source_id": source.id,
                "knowledge_base_id": source.knowledge_base_id,
                "status": source.status,
                "storage_verified": source.storage_verified,
                "source_origin": source.source_origin,
                "page_count": source.page_count,
                "content_unit_count": source.content_unit_count,
                "chunk_count": source.chunk_count,
                "extracted_text_bytes": source.extracted_text_bytes,
                "processing_version": source.processing_version,
                "extraction_completeness": source.extraction_completeness,
                "ocr_required": source.ocr_required,
                "ocr_pages": source.ocr_pages_json or [],
                "warnings": source.processing_warnings_json or [],
                "error_message": source.error_message,
                "processed_at": source.processed_at,
                "latest_job_id": latest_job.id if latest_job else None,
                "latest_job_status": latest_job.status if latest_job else None,
            }

    def validate_reprocess_confirm(self, confirm_replace: bool) -> None:
        if not confirm_replace:
            raise ValidationError("Reprocessing requires confirm_replace=true.")
        with self._db.session_scope():
            pass

    @staticmethod
    def is_job_active(status: str) -> bool:
        return status in ACTIVE_JOB_STATUSES
