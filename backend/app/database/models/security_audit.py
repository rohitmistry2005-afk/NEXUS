"""ORM model for Phase 16 persistent security & privacy audit trail."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class SecurityAuditEvent(Base):
    """Stores privacy-safe security audit telemetry without plaintext tokens or secrets."""

    __tablename__ = "security_audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="INFO")
    actor_role: Mapped[str | None] = mapped_column(String(32), nullable=True)
    actor_key_fingerprint: Mapped[str | None] = mapped_column(String(16), nullable=True)
    http_method: Mapped[str | None] = mapped_column(String(12), nullable=True)
    endpoint_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detail_summary: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, index=True
    )

    __table_args__ = (
        Index("ix_security_audit_type_created", "event_type", "created_at"),
    )
