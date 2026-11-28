"""SQLite-backed persistent job queue with strict state transitions and atomic claiming."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from backend.app.core.exceptions import EntityNotFoundError, ServiceConflictError
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService


class JobStatus(StrEnum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"


ALLOWED_JOB_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.PENDING: {JobStatus.QUEUED, JobStatus.CANCELLED, JobStatus.FAILED},
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED, JobStatus.FAILED},
    JobStatus.RUNNING: {
        JobStatus.COMPLETED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.INTERRUPTED,
    },
    JobStatus.INTERRUPTED: {JobStatus.QUEUED, JobStatus.CANCELLED, JobStatus.FAILED},
    JobStatus.FAILED: {JobStatus.QUEUED},
    JobStatus.COMPLETED: set(),
    JobStatus.CANCELLED: set(),
}

TERMINAL_JOB_STATUSES = {JobStatus.COMPLETED, JobStatus.CANCELLED}


def validate_job_transition(current: JobStatus, target: JobStatus) -> None:
    """Enforce valid job state machine transitions."""
    if target not in ALLOWED_JOB_TRANSITIONS[current]:
        raise ServiceConflictError(
            f"Invalid job status transition from {current.value} to {target.value}.",
            details={"current_status": current.value, "target_status": target.value},
        )


class PersistentJobQueue:
    """Thread-safe persistent job queue backed by SQLite."""

    def __init__(self, db: DatabaseManager, repo: JobRepository | None = None) -> None:
        self._db = db
        self._repo = repo or JobRepository()
        self._claim_lock = threading.Lock()

    def create_job(
        self,
        *,
        knowledge_base_id: str,
        source_id: str | None,
        job_type: str,
        priority: int = 5,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
        initial_status: JobStatus = JobStatus.QUEUED,
    ) -> IngestionJob:
        with self._db.session_scope() as session:
            return self._repo.create(
                session,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                job_type=job_type,
                status=initial_status.value,
                priority=priority,
                payload_json=payload or {},
                max_attempts=max_attempts,
            )

    def get_job(self, job_id: str) -> IngestionJob:
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(
                    f"Job '{job_id}' not found.",
                    details={"job_id": job_id},
                )
            return job

    def claim_next(self, worker_id: str) -> IngestionJob | None:
        """Atomically claim the next queued job ordered by priority then FIFO creation time."""
        with self._claim_lock, self._db.session_scope() as session:
            return self._repo.claim_next_queued_job(session, worker_id=worker_id)

    def update_progress(self, job_id: str, progress: int) -> IngestionJob:
        clamped = max(0, min(100, int(progress)))
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            now = datetime.now(UTC)
            job.progress = clamped
            job.heartbeat_at = now
            job.updated_at = now
            session.flush()
            session.refresh(job)
            return job

    def heartbeat(self, job_id: str) -> bool:
        """Update heartbeat timestamp and return whether cancellation was requested."""
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                return True
            now = datetime.now(UTC)
            job.heartbeat_at = now
            job.updated_at = now
            session.flush()
            return bool(job.cancellation_requested)

    def mark_completed(
        self, job_id: str, *, result: dict[str, Any] | None = None
    ) -> IngestionJob:
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            validate_job_transition(JobStatus(job.status), JobStatus.COMPLETED)
            now = datetime.now(UTC)
            job.status = JobStatus.COMPLETED.value
            job.progress = 100
            job.result_json = result or {}
            job.error_message = None
            job.completed_at = now
            job.heartbeat_at = now
            job.updated_at = now
            session.flush()
            session.refresh(job)
            return job

    def mark_failed(
        self,
        job_id: str,
        *,
        error_message: str,
        retryable: bool = False,
    ) -> IngestionJob:
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            current = JobStatus(job.status)
            validate_job_transition(current, JobStatus.FAILED)
            now = datetime.now(UTC)
            job.error_message = error_message[:2000]
            job.updated_at = now
            if (
                retryable
                and job.attempt_count < job.max_attempts
                and not job.cancellation_requested
            ):
                # Transition FAILED -> QUEUED atomically for bounded retry
                job.status = JobStatus.QUEUED.value
                job.worker_id = None
            else:
                job.status = JobStatus.FAILED.value
                job.completed_at = now
            session.flush()
            session.refresh(job)
            return job

    def request_cancellation(self, job_id: str, *, reason: str | None = None) -> IngestionJob:
        """Request cancellation; cancels queued/pending/interrupted jobs and syncs source."""
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            current = JobStatus(job.status)
            if current in TERMINAL_JOB_STATUSES or current == JobStatus.FAILED:
                raise ServiceConflictError(
                    f"Cannot cancel job in terminal status '{current.value}'.",
                    details={"job_id": job_id, "status": current.value},
                )

            now = datetime.now(UTC)
            job.cancellation_requested = True
            job.updated_at = now
            if current in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.INTERRUPTED):
                validate_job_transition(current, JobStatus.CANCELLED)
                job.status = JobStatus.CANCELLED.value
                job.completed_at = now
                job.error_message = reason or "Cancelled before execution."
                self._sync_source_on_cancel(session, job, job.error_message)
            elif reason:
                job.error_message = reason
            session.flush()
            session.refresh(job)
            return job

    def _sync_source_on_cancel(self, session, job: IngestionJob, reason: str) -> None:
        if job.job_type != "document_ingestion" or not job.source_id:
            return
        source = SourceRepository().get_by_id(session, job.source_id)
        if source is None:
            return
        if source.status in (SourceStatus.QUEUED.value, SourceStatus.PROCESSING.value):
            payload = job.payload_json or {}
            prev_status = payload.get("previous_source_status")
            if source.content_generation >= 1 and prev_status in (
                SourceStatus.READY.value,
                SourceStatus.PARTIALLY_READY.value,
            ):
                source.status = prev_status
            else:
                source.status = SourceStatus.CANCELLED.value
                source.error_message = reason[:2000]
            source.updated_at = datetime.now(UTC)
            LifecycleService().record_event(
                session,
                source_id=source.id,
                knowledge_base_id=source.knowledge_base_id,
                content_generation=source.content_generation,
                event_type=LifecycleEventType.SOURCE_PROCESSING_CANCELLED,
                payload={"job_id": job.id, "restored_status": source.status},
            )

    def mark_cancelled(self, job_id: str, *, reason: str = "Job cancelled.") -> IngestionJob:
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            current = JobStatus(job.status)
            if current == JobStatus.CANCELLED:
                return job
            validate_job_transition(current, JobStatus.CANCELLED)
            now = datetime.now(UTC)
            job.status = JobStatus.CANCELLED.value
            job.cancellation_requested = True
            job.error_message = reason[:2000]
            job.completed_at = now
            job.updated_at = now
            session.flush()
            session.refresh(job)
            return job

    def mark_interrupted(
        self,
        job_id: str,
        *,
        reason: str = "Job interrupted during execution; manual review required before re-queue.",
    ) -> IngestionJob:
        with self._db.session_scope() as session:
            job = self._repo.get_by_id(session, job_id)
            if job is None:
                raise EntityNotFoundError(f"Job '{job_id}' not found.")
            current = JobStatus(job.status)
            if current == JobStatus.INTERRUPTED:
                return job
            validate_job_transition(current, JobStatus.INTERRUPTED)
            now = datetime.now(UTC)
            job.status = JobStatus.INTERRUPTED.value
            job.error_message = reason[:2000]
            job.result_json = {
                **(job.result_json or {}),
                "interrupted_at_utc": now.isoformat(),
                "previous_worker_id": job.worker_id,
            }
            job.worker_id = None
            job.updated_at = now
            session.flush()
            session.refresh(job)
            return job

    def list_running_jobs(self) -> list[IngestionJob]:
        with self._db.session_scope() as session:
            return self._repo.list_by_status(session, JobStatus.RUNNING.value)

    def has_queued_jobs(self) -> bool:
        with self._db.session_scope() as session:
            return len(self._repo.list_by_status(session, JobStatus.QUEUED.value)) > 0
