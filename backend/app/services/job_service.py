"""Business logic for persistent IngestionJob creation, querying, and cancellation."""

from __future__ import annotations

from typing import Any

from backend.app.core.exceptions import EntityNotFoundError, ValidationError
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.worker_manager import WorkerManager
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.jobs.dispatcher import JobDispatcher, JobHandlerRegistry
from backend.app.jobs.queue import JobStatus, PersistentJobQueue


class JobService:
    """Coordinates job admission, persistence, dispatching, and cooperative cancellation."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        queue: PersistentJobQueue,
        registry: JobHandlerRegistry,
        dispatcher: JobDispatcher,
        resource_guard: ResourceGuard,
        worker_manager: WorkerManager,
        kb_repo: KnowledgeRepository | None = None,
        source_repo: SourceRepository | None = None,
        job_repo: JobRepository | None = None,
    ) -> None:
        self._db = db
        self._queue = queue
        self._registry = registry
        self._dispatcher = dispatcher
        self._resource_guard = resource_guard
        self._workers = worker_manager
        self._kb_repo = kb_repo or KnowledgeRepository()
        self._source_repo = source_repo or SourceRepository()
        self._job_repo = job_repo or JobRepository()

    def create_job(
        self,
        *,
        knowledge_base_id: str,
        source_id: str | None,
        job_type: str,
        priority: int = 5,
        max_attempts: int = 3,
        payload_json: dict[str, Any] | None = None,
    ) -> IngestionJob:
        handler = self._registry.get(job_type)
        payload = payload_json or {}
        estimated_peak = handler.estimate_peak_storage_bytes(payload)

        # Evaluate system resource capacity before admitting job into the persistent queue
        self._resource_guard.admit_job(
            job_id="pre-admission",
            estimated_peak_storage_bytes=estimated_peak,
            is_heavy=handler.is_heavy,
            is_storage_intensive=handler.is_storage_intensive,
            check_concurrency=False,
            reserve_storage=False,
        )

        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, knowledge_base_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )
            if source_id is not None:
                source = self._source_repo.get_by_id(session, source_id)
                if source is None:
                    raise EntityNotFoundError(
                        f"Source '{source_id}' not found.",
                        details={"source_id": source_id},
                    )
                if source.knowledge_base_id != knowledge_base_id:
                    raise ValidationError(
                        "Source does not belong to the specified knowledge base.",
                        details={
                            "source_id": source_id,
                            "knowledge_base_id": knowledge_base_id,
                        },
                    )

        job = self._queue.create_job(
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            job_type=job_type,
            priority=priority,
            payload=payload,
            max_attempts=max_attempts,
            initial_status=JobStatus.QUEUED,
        )
        self._dispatcher.notify()
        return job

    def get_job(self, job_id: str) -> IngestionJob:
        return self._queue.get_job(job_id)

    def list_jobs(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        knowledge_base_id: str | None = None,
        source_id: str | None = None,
        status: str | None = None,
        job_type: str | None = None,
    ) -> tuple[list[IngestionJob], int]:
        with self._db.session_scope() as session:
            return self._job_repo.list_paginated(
                session,
                offset=offset,
                limit=limit,
                knowledge_base_id=knowledge_base_id,
                source_id=source_id,
                status=status,
                job_type=job_type,
            )

    def cancel_job(self, job_id: str) -> IngestionJob:
        updated = self._queue.request_cancellation(
            job_id, reason="Cancellation requested by API client."
        )
        self._workers.cancel_job(job_id, reason="Cancellation requested by API client.")
        return updated
