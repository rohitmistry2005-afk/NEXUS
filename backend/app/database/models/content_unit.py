"""ContentUnit ORM model representing extracted structural document segments."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON,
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
    from backend.app.database.models.source import Source


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ContentUnit(Base):
    """Structured content unit extracted from a verified uploaded source."""

    __tablename__ = "content_units"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    unit_type: Mapped[str] = mapped_column(String(32), nullable=False)
    sequence_index: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    paragraph_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    line_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    line_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heading_path_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    bounding_box_json: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    audio_segment_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    audio_start_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_frame_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    extraction_status: Mapped[str] = mapped_column(String(32), nullable=False, default="COMPLETE")
    processor_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0")
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=text("1")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    source: Mapped[Source] = relationship(back_populates="content_units")

    __table_args__ = (
        UniqueConstraint("source_id", "sequence_index", name="uq_content_units_source_seq"),
        CheckConstraint("sequence_index >= 0", name="content_unit_sequence_non_negative"),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="content_unit_page_positive",
        ),
        CheckConstraint(
            "paragraph_index IS NULL OR paragraph_index >= 0",
            name="content_unit_paragraph_non_negative",
        ),
        CheckConstraint(
            "line_start IS NULL OR line_start >= 1",
            name="content_unit_line_start_positive",
        ),
        CheckConstraint(
            "line_end IS NULL OR line_end >= 1",
            name="content_unit_line_end_positive",
        ),
        Index("ix_content_units_source_seq", "source_id", "sequence_index"),
        Index("ix_content_units_kb_source", "knowledge_base_id", "source_id"),
    )
