"""Citation ORM model storing verifiable provenance and deletion-aware availability."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Citation(Base):
    """Server-validated evidence citation linked to a persistent assistant Message."""

    __tablename__ = "citations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    message_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    source_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    chunk_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    evidence_identifier: Mapped[str] = mapped_column(String(16), nullable=False)
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    index_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_location_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    content_unit_references_json: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    supporting_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    availability_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="AVAILABLE", index=True
    )
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    visual_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    structured_table_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("structured_tables.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    structured_query_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("analytical_query_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    cell_references_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    audio_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("audio_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    audio_transcript_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("audio_transcripts.id", ondelete="SET NULL"),
        nullable=True,
    )
    audio_start_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_segment_ids_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    video_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    video_frame_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_frames.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    video_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_end_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extraction_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    coordinate_space: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        Index("ix_citations_msg_eid", "message_id", "evidence_identifier"),
        Index("ix_citations_src_avail", "source_id", "availability_status"),
    )
