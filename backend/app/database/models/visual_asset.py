"""VisualAsset and VisualVectorReference ORM models for Phase 6 visual intelligence."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class VisualAsset(Base):
    """Managed image or extracted PDF visual region tracked by source content generation."""

    __tablename__ = "visual_assets"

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
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False)
    original_storage_reference: Mapped[str | None] = mapped_column(String(512), nullable=True)
    derivative_storage_reference: Mapped[str | None] = mapped_column(String(512), nullable=True)
    derivative_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    derivative_byte_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    thumbnail_storage_reference: Mapped[str | None] = mapped_column(String(512), nullable=True)
    thumbnail_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    thumbnail_byte_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    render_warnings_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    perceptual_hash: Mapped[str | None] = mapped_column(String(32), nullable=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    media_type: Mapped[str] = mapped_column(String(64), nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bounding_box_json: Mapped[list[float] | dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    coordinate_space: Mapped[str] = mapped_column(
        String(32), nullable=False, default="IMAGE_PIXELS"
    )
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="DISCOVERED", index=True
    )
    visual_index_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    video_asset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_frame_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    video_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="visual_asset_gen_positive"),
        CheckConstraint("width > 0 AND height > 0", name="visual_asset_dims_positive"),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="visual_asset_page_positive",
        ),
        Index(
            "ix_visual_assets_src_gen_status",
            "source_id",
            "content_generation",
            "processing_status",
        ),
        Index("ix_visual_assets_kb_status", "knowledge_base_id", "processing_status"),
    )


class VisualVectorReference(Base):
    """Cross-store provenance linking SQLite VisualAssets to Qdrant nexus_visual_v1."""

    __tablename__ = "visual_vector_references"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    visual_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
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
    embedding_model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("embedding_models.id", ondelete="RESTRICT"),
        nullable=False,
    )
    collection_name: Mapped[str] = mapped_column(
        String(128), nullable=False, default="nexus_visual_v1"
    )
    qdrant_point_id: Mapped[str] = mapped_column(String(64), nullable=False)
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    visual_index_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    preprocessing_version: Mapped[str] = mapped_column(
        String(32), nullable=False, default="clip-vit-b32-v1"
    )
    dimension: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    index_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="PENDING", index=True
    )
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint(
            "collection_name",
            "qdrant_point_id",
            name="uq_visual_vec_refs_col_point",
        ),
        Index(
            "ix_visual_vec_refs_src_gen_status",
            "source_id",
            "content_generation",
            "index_status",
        ),
        CheckConstraint("content_generation >= 1", name="visual_vec_ref_gen_positive"),
        CheckConstraint("dimension > 0", name="visual_vec_ref_dim_positive"),
    )


class VisualAssetOccurrence(Base):
    """Tracks every page/location occurrence of a deduplicated PDF/visual asset."""

    __tablename__ = "visual_asset_occurrences"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    visual_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="CASCADE"),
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
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    occurrence_index: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    bounding_box_json: Mapped[list[float] | dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    coordinate_space: Mapped[str] = mapped_column(String(32), nullable=False, default="PDF_POINTS")
    nearby_text: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="visual_occ_gen_positive"),
        CheckConstraint("occurrence_index >= 0", name="visual_occ_index_non_negative"),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="visual_occ_page_positive",
        ),
        Index("ix_visual_occ_src_gen", "source_id", "content_generation"),
    )
