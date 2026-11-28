"""Repository for IngestionJob persistence and atomic SQLite queue claiming."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from backend.app.database.models.ingestion_job import IngestionJob

ACTIVE_JOB_STATUSES = ("PENDING", "QUEUED", "RUNNING")


class JobRepository:
    """Encapsulates SQLAlchemy persistence and atomic claiming for IngestionJob records."""

    def create(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_id: str | None,
        job_type: str,
        status: str,
        priority: int,
        payload_json: dict[str, Any],
        max_attempts: int,
    ) -> IngestionJob:
        job = IngestionJob(
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            job_type=job_type,
            status=status,
            priority=priority,
            progress=0,
            payload_json=payload_json,
            attempt_count=0,
            max_attempts=max_attempts,
            cancellation_requested=False,
        )
        session.add(job)
        session.flush()
        session.refresh(job)
        return job

    def get_by_id(self, session: Session, job_id: str) -> IngestionJob | None:
        return session.get(IngestionJob, job_id)

    def list_paginated(
        self,
        session: Session,
        *,
        offset: int = 0,
        limit: int = 20,
        knowledge_base_id: str | None = None,
        source_id: str | None = None,
        status: str | None = None,
        job_type: str | None = None,
    ) -> tuple[list[IngestionJob], int]:
        base_stmt = select(IngestionJob)
        count_stmt = select(func.count()).select_from(IngestionJob)
        if knowledge_base_id is not None:
            base_stmt = base_stmt.where(IngestionJob.knowledge_base_id == knowledge_base_id)
            count_stmt = count_stmt.where(IngestionJob.knowledge_base_id == knowledge_base_id)
        if source_id is not None:
            base_stmt = base_stmt.where(IngestionJob.source_id == source_id)
            count_stmt = count_stmt.where(IngestionJob.source_id == source_id)
        if status is not None:
            base_stmt = base_stmt.where(IngestionJob.status == status)
            count_stmt = count_stmt.where(IngestionJob.status == status)
        if job_type is not None:
            base_stmt = base_stmt.where(IngestionJob.job_type == job_type)
            count_stmt = count_stmt.where(IngestionJob.job_type == job_type)

        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                base_stmt.order_by(IngestionJob.created_at.desc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def count_active_for_knowledge_base(self, session: Session, knowledge_base_id: str) -> int:
        stmt = (
            select(func.count())
            .select_from(IngestionJob)
            .where(
                IngestionJob.knowledge_base_id == knowledge_base_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
        )
        return int(session.scalar(stmt) or 0)

    def count_active_for_source(self, session: Session, source_id: str) -> int:
        stmt = (
            select(func.count())
            .select_from(IngestionJob)
            .where(
                IngestionJob.source_id == source_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
        )
        return int(session.scalar(stmt) or 0)

    def list_active_for_source(self, session: Session, source_id: str) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.source_id == source_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
            .order_by(IngestionJob.created_at.asc())
        )
        return list(session.scalars(stmt).all())

    def count_running(self, session: Session) -> int:
        stmt = (
            select(func.count())
            .select_from(IngestionJob)
            .where(IngestionJob.status == "RUNNING")
        )
        return int(session.scalar(stmt) or 0)

    def list_by_status(self, session: Session, status: str) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.status == status)
            .order_by(IngestionJob.priority.asc(), IngestionJob.created_at.asc())
        )
        return list(session.scalars(stmt).all())

    def claim_next_queued_job(
        self, session: Session, *, worker_id: str
    ) -> IngestionJob | None:
        """Atomically claim the highest-priority oldest QUEUED job (FIFO within priority)."""
        candidate_id = session.scalar(
            select(IngestionJob.id)
            .where(
                IngestionJob.status == "QUEUED",
                IngestionJob.cancellation_requested.is_(False),
                IngestionJob.attempt_count < IngestionJob.max_attempts,
            )
            .order_by(IngestionJob.priority.asc(), IngestionJob.created_at.asc())
            .limit(1)
        )
        if candidate_id is None:
            return None

        now = datetime.now(UTC)
        res = session.execute(
            update(IngestionJob)
            .where(
                IngestionJob.id == candidate_id,
                IngestionJob.status == "QUEUED",
            )
            .values(
                status="RUNNING",
                worker_id=worker_id,
                attempt_count=IngestionJob.attempt_count + 1,
                started_at=now,
                heartbeat_at=now,
                updated_at=now,
            )
        )
        if res.rowcount != 1:
            return None
        session.flush()
        return session.get(IngestionJob, candidate_id)

    def delete_terminal_for_source(self, session: Session, source_id: str) -> int:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.source_id == source_id,
                IngestionJob.status.notin_(ACTIVE_JOB_STATUSES),
            )
        )
        jobs = list(session.scalars(stmt).all())
        for job in jobs:
            session.delete(job)
        session.flush()
        return len(jobs)

    def delete_terminal_for_kb(self, session: Session, knowledge_base_id: str) -> int:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.knowledge_base_id == knowledge_base_id,
                IngestionJob.status.notin_(ACTIVE_JOB_STATUSES),
            )
        )
        jobs = list(session.scalars(stmt).all())
        for job in jobs:
            session.delete(job)
        session.flush()
        return len(jobs)
