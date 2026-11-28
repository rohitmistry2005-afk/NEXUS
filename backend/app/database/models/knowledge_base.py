"""KnowledgeBase ORM model."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base

if TYPE_CHECKING:
    from backend.app.database.models.ingestion_job import IngestionJob
    from backend.app.database.models.source import Source


def _utc_now() -> datetime:
    return datetime.now(UTC)


class KnowledgeBase(Base):
    """Logical knowledge repository isolating sources and future indexed content."""

    __tablename__ = "knowledge_bases"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    sources: Mapped[list[Source]] = relationship(
        back_populates="knowledge_base",
        passive_deletes=True,
    )
    jobs: Mapped[list[IngestionJob]] = relationship(
        back_populates="knowledge_base",
        passive_deletes=True,
    )

    __table_args__ = (Index("ix_knowledge_bases_status_created", "status", "created_at"),)
