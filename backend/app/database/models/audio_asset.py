"""ORM models for Phase 8 audio assets, Whisper transcripts, and timestamped segments."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AudioAsset(Base):
    """Source-scoped validated audio recording metadata & processing lifecycle."""

    __tablename__ = "audio_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=text("1")
    )
    original_storage_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    original_file_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    container_format: Mapped[str] = mapped_column(String(32), nullable=False)
    codec: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    source_channels: Mapped[int] = mapped_column(Integer, nullable=False)
    source_bitrate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    media_type: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="UPLOADED", index=True
    )
    stream_start_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    container_origin_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    timing_provenance: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pts_derived",
        server_default=text("'pts_derived'"),
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="audio_asset_gen_positive"),
        CheckConstraint("duration_ms >= 0", name="audio_asset_dur_non_negative"),
        CheckConstraint("source_sample_rate >= 1", name="audio_asset_sr_positive"),
        CheckConstraint("source_channels >= 1", name="audio_asset_ch_positive"),
        Index(
            "ix_audio_assets_src_gen_status",
            "source_id",
            "content_generation",
            "processing_status",
        ),
    )


class AudioTranscript(Base):
    """Whisper speech-recognition transcript header & configuration provenance."""

    __tablename__ = "audio_transcripts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    audio_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("audio_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=text("1")
    )
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    detected_language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    language_detection_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    transcription_config_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    transcription_config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    segment_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    declared_duration_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    decoded_duration_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    decoded_sample_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    corrupted_packet_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    estimated_lost_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    silence_window_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    coverage_metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    processing_completeness: Mapped[str] = mapped_column(
        String(32), nullable=False, default="COMPLETE"
    )
    processing_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    transcript_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="TRANSCRIBED", index=True
    )
    warnings_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="audio_tr_gen_positive"),
        CheckConstraint("segment_count >= 0", name="audio_tr_seg_non_negative"),
        Index("ix_audio_tr_src_gen_status", "source_id", "content_generation", "status"),
    )


class AudioSegment(Base):
    """Timestamped speech-recognition segment belonging to an AudioTranscript."""

    __tablename__ = "audio_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    transcript_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("audio_transcripts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    audio_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("audio_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default=text("1")
    )
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    timing_provenance: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="whisper_segment_timestamps",
        server_default=text("'whisper_segment_timestamps'"),
    )
    timing_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    confidence_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    warnings_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("transcript_id", "segment_index", name="uq_audio_seg_tr_idx"),
        CheckConstraint("segment_index >= 0", name="audio_seg_idx_non_negative"),
        CheckConstraint("start_ms >= 0", name="audio_seg_start_non_negative"),
        CheckConstraint("end_ms > start_ms", name="audio_seg_end_gt_start"),
        Index("ix_audio_seg_tr_time", "transcript_id", "start_ms", "end_ms"),
    )
