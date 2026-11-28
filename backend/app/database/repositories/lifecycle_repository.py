"""Repository for persistent LifecycleEvent outbox operations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models.lifecycle_event import LifecycleEvent


class LifecycleRepository:
    """Encapsulates SQLite persistence for outbox lifecycle events."""

    def create(
        self,
        session: Session,
        *,
        source_id: str | None,
        knowledge_base_id: str,
        content_generation: int,
        event_type: str,
        payload_json: dict[str, Any] | None = None,
        status: str = "PENDING",
    ) -> LifecycleEvent:
        evt = LifecycleEvent(
            source_id=source_id,
            knowledge_base_id=knowledge_base_id,
            content_generation=content_generation,
            event_type=event_type,
            status=status,
            payload_json=payload_json or {},
        )
        session.add(evt)
        session.flush()
        return evt

    def list_pending(self, session: Session, *, limit: int = 100) -> list[LifecycleEvent]:
        stmt = (
            select(LifecycleEvent)
            .where(LifecycleEvent.status.in_(("PENDING", "FAILED")))
            .order_by(LifecycleEvent.created_at.asc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def list_for_source(self, session: Session, source_id: str) -> list[LifecycleEvent]:
        stmt = (
            select(LifecycleEvent)
            .where(LifecycleEvent.source_id == source_id)
            .order_by(LifecycleEvent.created_at.asc())
        )
        return list(session.scalars(stmt).all())

    def mark_completed(self, session: Session, evt: LifecycleEvent) -> LifecycleEvent:
        now = datetime.now(UTC)
        evt.status = "COMPLETED"
        evt.last_attempted_at = now
        evt.completed_at = now
        evt.error_message = None
        session.flush()
        return evt

    def mark_failed(
        self, session: Session, evt: LifecycleEvent, error_message: str
    ) -> LifecycleEvent:
        now = datetime.now(UTC)
        evt.status = "FAILED"
        evt.attempt_count += 1
        evt.last_attempted_at = now
        evt.error_message = error_message[:2000]
        session.flush()
        return evt
