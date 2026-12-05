"""Chunk and ChunkContentUnit ORM models for token-aware chunks and multi-unit provenance."""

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
)
from sqlalchemy import text as sa_text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base

if TYPE_CHECKING:
    from backend.app.database.models.source import Source


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Chunk(Base):
    """Deterministic, token-bounded text chunk with complete source provenance."""

    __tablename__ = "chunks"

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
    primary_content_unit_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("content_units.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    sequence_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    tokenizer_identifier: Mapped[str] = mapped_column(String(128), nullable=False)
    tokenizer_version: Mapped[str] = mapped_column(String(64), nullable=False)
    tokenizer_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=sa_text("1")
    )
    chunking_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    chunking_version: Mapped[str] = mapped_column(String(32), nullable=False)
    normalized_start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    normalized_end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    audio_transcript_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    audio_start_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_frame_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heading_path_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    source: Mapped[Source] = relationship(back_populates="chunks")
    unit_links: Mapped[list[ChunkContentUnit]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        UniqueConstraint("source_id", "sequence_index", name="uq_chunks_source_seq"),
        CheckConstraint("sequence_index >= 0", name="chunk_sequence_non_negative"),
        CheckConstraint("token_count >= 1", name="chunk_token_count_positive"),
        CheckConstraint("normalized_start_offset >= 0", name="chunk_start_offset_non_negative"),
        CheckConstraint(
            "normalized_end_offset >= normalized_start_offset",
            name="chunk_offset_order_valid",
        ),
        Index("ix_chunks_source_seq", "source_id", "sequence_index"),
        Index("ix_chunks_kb_source", "knowledge_base_id", "source_id"),
    )


class ChunkContentUnit(Base):
    """Association mapping chunks to all contributing ContentUnits in sequence order."""

    __tablename__ = "chunk_content_units"

    chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    content_unit_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("content_units.id", ondelete="CASCADE"),
        primary_key=True,
    )
    position_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    chunk: Mapped[Chunk] = relationship(back_populates="unit_links")
