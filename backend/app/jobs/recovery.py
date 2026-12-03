"""Idempotent startup recovery and lifecycle reconciliation for jobs and sources."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.source import Source
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.jobs.queue import PersistentJobQueue
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService

logger = get_logger("job_recovery")


def recover_interrupted_jobs(
    queue: PersistentJobQueue,
    *,
    db: DatabaseManager | None = None,
    storage_manager: StorageManager | None = None,
    settings: Settings | None = None,
    vector_store: QdrantLocalVectorStore | None = None,
    generation_manager: object | None = None,
) -> list[str]:
    """Reconcile stale RUNNING jobs and orphaned QUEUED/PROCESSING sources idempotently.

    - Transitions stale RUNNING jobs to INTERRUPTED without blindly retrying.
    - Reconciles orphaned QUEUED/PROCESSING sources that have no active job:
      restores READY/PARTIALLY_READY when committed generation exists, else marks FAILED.
    - Never deletes user-uploaded source files.
    """
    stale_running = queue.list_running_jobs()
    recovered_ids: list[str] = []
    for job in stale_running:
        queue.mark_interrupted(
            job.id,
            reason=(
                "Job was found in RUNNING state on startup and transitioned to INTERRUPTED "
                "to prevent duplicate or inconsistent side effects."
            ),
        )
        recovered_ids.append(job.id)

    reconciled_sources: list[dict[str, Any]] = []
    target_db = db or queue._db
    job_repo = JobRepository()
    lifecycle = LifecycleService()

    with target_db.session_scope() as session:
        orphaned = list(
            session.scalars(
                select(Source).where(
                    Source.status.in_((SourceStatus.QUEUED.value, SourceStatus.PROCESSING.value))
                )
            ).all()
        )
        for src in orphaned:
            active_count = job_repo.count_active_for_source(session, src.id)
            if active_count > 0:
                continue

            if src.content_generation >= 1 and src.chunk_count > 0:
                restored = (
                    SourceStatus.PARTIALLY_READY.value
                    if src.extraction_completeness == "PARTIAL"
                    else SourceStatus.READY.value
                )
                src.status = restored
                src.error_message = (
                    "Recovered interrupted reprocessing; prior committed generation preserved."
                )
            else:
                src.status = SourceStatus.FAILED.value
                src.error_message = (
                    "Reconciled orphaned ingestion state on startup; no active job remained."
                )
                lifecycle.record_event(
                    session,
                    source_id=src.id,
                    knowledge_base_id=src.knowledge_base_id,
                    content_generation=src.content_generation,
                    event_type=LifecycleEventType.SOURCE_PROCESSING_FAILED,
                    payload={"reason": "startup_orphan_reconciliation"},
                )
            src.updated_at = datetime.now(UTC)
            reconciled_sources.append({"source_id": src.id, "status": src.status})

    if storage_manager is not None:
        storage_manager.cleanup_expired(dry_run=False, tmp_ttl_hours=24)

    if settings is not None and vector_store is not None:
        try:
            VectorReconciliationService(settings, target_db, vector_store).reconcile(dry_run=False)
        except Exception as exc:
            logger.warning(
                "Startup vector reconciliation skipped or failed",
                extra={"extra_fields": {"error": str(exc)}},
            )

    if generation_manager is not None and hasattr(generation_manager, "reconcile_interrupted_runs"):
        try:
            reconciled_runs = generation_manager.reconcile_interrupted_runs()
            if reconciled_runs:
                logger.warning(
                    "Reconciled interrupted generation runs on startup",
                    extra={"extra_fields": {"generation_run_ids": reconciled_runs}},
                )
        except Exception as exc:
            logger.warning(
                "Startup generation run reconciliation skipped or failed",
                extra={"extra_fields": {"error": str(exc)}},
            )

    try:
        from backend.app.database.repositories.structured_repository import StructuredRepository

        with target_db.session_scope() as session:
            interrupted_aruns = StructuredRepository().mark_query_runs_interrupted(
                session,
                reason=(
                    "Analytical query run was left in RUNNING state on startup and marked "
                    "INTERRUPTED."
                ),
            )
            if interrupted_aruns:
                logger.warning(
                    "Reconciled interrupted analytical query runs on startup",
                    extra={"extra_fields": {"analytical_run_ids": interrupted_aruns}},
                )
    except Exception as exc:
        logger.warning(
            "Startup analytical run reconciliation skipped or failed",
            extra={"extra_fields": {"error": str(exc)}},
        )

    if recovered_ids or reconciled_sources:
        logger.warning(
            "Startup lifecycle recovery completed",
            extra={
                "extra_fields": {
                    "recovered_job_ids": recovered_ids,
                    "reconciled_sources": reconciled_sources,
                }
            },
        )
    return recovered_ids
