"""ORM models for Phase 9 video assets and sampled timestamped video frames."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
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


class VideoAsset(Base):
    """Source-scoped validated video container metadata, sampling policy, & coverage telemetry."""

    __tablename__ = "video_assets"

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
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    rotation_degrees: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    has_audio: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    audio_codec: Mapped[str | None] = mapped_column(String(64), nullable=True)
    audio_sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stream_start_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    container_origin_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    timing_provenance: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pts_derived", server_default=text("'pts_derived'")
    )
    media_type: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="UPLOADED", index=True
    )
    processing_completeness: Mapped[str] = mapped_column(
        String(32), nullable=False, default="COMPLETE", server_default=text("'COMPLETE'")
    )
    decoded_frame_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    retained_frame_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    unique_frame_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    ocr_evaluated_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    corrupted_packet_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    estimated_lost_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    frame_sampling_policy_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    coverage_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    warnings_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="video_asset_gen_positive"),
        CheckConstraint("duration_ms >= 0", name="video_asset_dur_non_negative"),
        CheckConstraint("width >= 1 AND height >= 1", name="video_asset_dims_positive"),
        Index(
            "ix_video_assets_src_gen_status",
            "source_id",
            "content_generation",
            "processing_status",
        ),
    )


class VideoFrame(Base):
    """Sampled timestamped keyframe or occurrence linked to a VideoAsset & optional VisualAsset."""

    __tablename__ = "video_frames"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    video_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_assets.id", ondelete="CASCADE"),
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
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_hint_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timing_provenance: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pts_derived", server_default=text("'pts_derived'")
    )
    extraction_reason: Mapped[str] = mapped_column(String(32), nullable=False, default="interval")
    scene_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    visual_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    is_duplicate: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    duplicate_of_frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duplicate_hamming: Mapped[int | None] = mapped_column(Integer, nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    perceptual_hash: Mapped[str] = mapped_column(String(32), nullable=False)
    derivative_storage_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    derivative_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    derivative_byte_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    thumbnail_storage_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    thumbnail_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    thumbnail_byte_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ocr_text_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    ocr_word_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    ocr_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="NOT_RUN", server_default=text("'NOT_RUN'")
    )
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="READY", index=True
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("video_asset_id", "frame_index", name="uq_video_frames_asset_idx"),
        CheckConstraint("frame_index >= 0", name="video_frame_idx_non_negative"),
        CheckConstraint("timestamp_ms >= 0", name="video_frame_ts_non_negative"),
        Index("ix_video_frames_asset_ts", "video_asset_id", "timestamp_ms"),
    )
