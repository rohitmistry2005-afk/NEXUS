"""ORM models for Phase 7 structured datasets, extracted tables, schemas, rows, & analytics."""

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


class StructuredDataset(Base):
    """Source-scoped structured dataset container (CSV/TSV, Excel workbook, or doc tables)."""

    __tablename__ = "structured_datasets"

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
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_format: Mapped[str] = mapped_column(String(32), nullable=False)
    sheet_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    table_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warnings_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ACTIVE", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="structured_ds_gen_positive"),
        Index("ix_structured_ds_src_gen", "source_id", "content_generation"),
    )


class StructuredTable(Base):
    """Canonical structured table parsed from CSV/TSV/XLSX/PDF/DOCX with typed schema."""

    __tablename__ = "structured_tables"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("structured_datasets.id", ondelete="CASCADE"),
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
    table_name: Mapped[str] = mapped_column(String(255), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    sheet_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    table_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    header_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    title_caption: Mapped[str | None] = mapped_column(String(512), nullable=True)
    schema_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    profile_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    quality_warnings_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="EXTRACTED", index=True
    )
    vector_point_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    structured_index_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("content_generation >= 1", name="structured_tbl_gen_positive"),
        CheckConstraint("row_count >= 0", name="structured_tbl_rows_non_negative"),
        CheckConstraint("column_count >= 1", name="structured_tbl_cols_positive"),
        Index(
            "ix_structured_tbl_src_gen_status",
            "source_id",
            "content_generation",
            "processing_status",
        ),
        Index("ix_structured_tbl_kb_status", "knowledge_base_id", "processing_status"),
    )


class StructuredColumn(Base):
    """Per-column inferred type, distribution metrics, and quality diagnostics."""

    __tablename__ = "structured_columns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    table_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("structured_tables.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    column_index: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_header: Mapped[str] = mapped_column(String(255), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    inferred_type: Mapped[str] = mapped_column(String(32), nullable=False)
    nullable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    distinct_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    null_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    min_value: Mapped[str | None] = mapped_column(String(255), nullable=True)
    max_value: Mapped[str | None] = mapped_column(String(255), nullable=True)
    mean_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    sum_value: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sample_values_json: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)
    type_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    quality_notes_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("table_id", "column_index", name="uq_structured_col_tbl_idx"),
        CheckConstraint("column_index >= 0", name="structured_col_idx_non_negative"),
    )


class StructuredRow(Base):
    """Bounded typed + verbatim raw cell rows belonging to a StructuredTable."""

    __tablename__ = "structured_rows"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    table_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("structured_tables.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_cells_json: Mapped[dict[str, str | None]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    typed_cells_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    row_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("table_id", "row_index", name="uq_structured_row_tbl_idx"),
        Index("ix_structured_row_tbl_idx", "table_id", "row_index"),
        CheckConstraint("row_index >= 0", name="structured_row_idx_non_negative"),
    )


class AnalyticalQueryRun(Base):
    """Auditable persisted record of validated structured query plan planning & execution."""

    __tablename__ = "analytical_query_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    table_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("structured_tables.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("structured_datasets.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    content_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    generation_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("generation_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    planner_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="deterministic")
    query_plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    plan_version: Mapped[str | None] = mapped_column(String(32), nullable=True, default="1.0")
    plan_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    result_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    precision_policy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    completeness_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lineage_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="VALIDATED")
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False, default="COMPLETED")
    result_rows_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    result_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    citation_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    row_count_scanned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    execution_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_utc_now, onupdate=_utc_now
    )
