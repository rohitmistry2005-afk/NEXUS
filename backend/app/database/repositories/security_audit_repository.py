"""Repository for persisting and summarizing security audit events."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.security_audit import SecurityAuditEvent


class SecurityAuditRepository:
    """Data-access layer for security_audit_events."""

    def create_event(
        self,
        session: Session,
        *,
        event_type: str,
        severity: str = "INFO",
        actor_role: str | None = None,
        actor_key_fingerprint: str | None = None,
        http_method: str | None = None,
        endpoint_path: str | None = None,
        client_ip: str | None = None,
        status_code: int | None = None,
        detail_summary: str = "",
        correlation_id: str | None = None,
    ) -> SecurityAuditEvent:
        row = SecurityAuditEvent(
            event_type=event_type[:64],
            severity=severity[:16],
            actor_role=actor_role[:32] if actor_role else None,
            actor_key_fingerprint=actor_key_fingerprint[:16] if actor_key_fingerprint else None,
            http_method=http_method[:12] if http_method else None,
            endpoint_path=endpoint_path[:256] if endpoint_path else None,
            client_ip=client_ip[:64] if client_ip else None,
            status_code=status_code,
            detail_summary=detail_summary[:512],
            correlation_id=correlation_id[:64] if correlation_id else None,
        )
        session.add(row)
        session.flush()
        return row

    def list_recent(
        self,
        session: Session,
        *,
        limit: int = 25,
        event_type: str | None = None,
    ) -> list[SecurityAuditEvent]:
        stmt = select(SecurityAuditEvent).order_by(SecurityAuditEvent.created_at.desc())
        if event_type:
            stmt = stmt.where(SecurityAuditEvent.event_type == event_type)
        stmt = stmt.limit(max(1, min(limit, 200)))
        return list(session.scalars(stmt).all())

    def count_by_type_since(
        self,
        session: Session,
        *,
        hours: int = 24,
    ) -> dict[str, int]:
        cutoff = datetime.now(UTC) - timedelta(hours=max(1, hours))
        stmt = (
            select(SecurityAuditEvent.event_type, func.count(SecurityAuditEvent.id))
            .where(SecurityAuditEvent.created_at >= cutoff)
            .group_by(SecurityAuditEvent.event_type)
        )
        rows = session.execute(stmt).all()
        return {str(ev): int(cnt) for ev, cnt in rows}
