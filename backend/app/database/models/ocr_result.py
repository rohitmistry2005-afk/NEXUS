"""OCRResult ORM model preserving extraction metadata, confidence, and word boxes."""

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
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class OCRResult(Base):
    """Persisted OCR outcome with explicit provenance, confidence, and transformed word boxes."""

    __tablename__ = "ocr_results"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    visual_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="CASCADE"),
        nullable=True,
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
    content_unit_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("content_units.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ocr_engine: Mapped[str] = mapped_column(String(32), nullable=False, default="tesseract")
    ocr_version: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    ocr_language: Mapped[str] = mapped_column(String(32), nullable=False, default="eng")
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    mean_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    word_boxes_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    processing_configuration_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    processing_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="COMPLETED", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="ocr_result_gen_positive"),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="ocr_result_page_positive",
        ),
        Index("ix_ocr_results_src_gen_status", "source_id", "content_generation", "status"),
    )
