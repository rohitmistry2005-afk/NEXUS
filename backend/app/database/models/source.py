"""Source ORM model."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base

if TYPE_CHECKING:
    from backend.app.database.models.chunk import Chunk
    from backend.app.database.models.content_unit import ContentUnit
    from backend.app.database.models.ingestion_job import IngestionJob
    from backend.app.database.models.knowledge_base import KnowledgeBase


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Source(Base):
    """Source record belonging to a KnowledgeBase (metadata-only or physically uploaded)."""

    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    relative_storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    media_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_extension: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    content_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="METADATA_ONLY")
    storage_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    source_origin: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="METADATA_ONLY",
        server_default=text("'METADATA_ONLY'"),
    )
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_unit_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    extracted_text_bytes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    processing_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    extraction_completeness: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ocr_required: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    ocr_pages_json: Mapped[list[int] | None] = mapped_column(JSON, nullable=True)
    processing_warnings_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    chunking_config_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    knowledge_base: Mapped[KnowledgeBase] = relationship(back_populates="sources")
    jobs: Mapped[list[IngestionJob]] = relationship(
        back_populates="source",
        passive_deletes=True,
    )
    content_units: Mapped[list[ContentUnit]] = relationship(
        back_populates="source",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="source",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        UniqueConstraint(
            "knowledge_base_id",
            "content_hash",
            name="uq_sources_kb_content_hash",
        ),
        CheckConstraint("file_size_bytes >= 0", name="source_file_size_non_negative"),
        Index("ix_sources_kb_status", "knowledge_base_id", "status"),
        Index("ix_sources_created_at", "created_at"),
        Index("ix_sources_status", "status"),
        Index("ix_sources_content_hash", "content_hash"),
    )
