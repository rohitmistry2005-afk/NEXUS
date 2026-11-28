"""Phase 4 ORM models: EmbeddingModel, SourceIndexState, and VectorReference."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class EmbeddingModel(Base):
    """Registered embedding model metadata and cryptographic integrity provenance."""

    __tablename__ = "embedding_models"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    repo_id: Mapped[str] = mapped_column(String(256), nullable=False)
    revision: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    modality: Mapped[str] = mapped_column(String(32), nullable=False, default="text")
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    max_sequence_length: Mapped[int] = mapped_column(Integer, nullable=False)
    pooling_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="mean")
    normalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    weights_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tokenizer_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="AVAILABLE")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        UniqueConstraint("model_name", "revision", name="uq_embedding_models_name_rev"),
        CheckConstraint("dimension > 0", name="embedding_dimension_positive"),
        CheckConstraint("max_sequence_length > 0", name="embedding_max_seq_positive"),
    )


class SourceIndexState(Base):
    """Tracks published and pending vector index generations per source and collection."""

    __tablename__ = "source_index_states"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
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
    collection_name: Mapped[str] = mapped_column(String(128), nullable=False)
    active_content_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pending_content_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_indexed_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    index_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="NOT_INDEXED", index=True
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        UniqueConstraint(
            "source_id",
            "embedding_model_id",
            "collection_name",
            name="uq_source_index_states_src_model_col",
        ),
        Index("ix_source_index_states_kb_status", "knowledge_base_id", "index_status"),
        CheckConstraint(
            "active_content_generation >= 0",
            name="source_index_active_gen_non_negative",
        ),
        CheckConstraint(
            "last_indexed_chunk_count >= 0",
            name="source_index_chunk_count_non_negative",
        ),
    )


class VectorReference(Base):
    """Cross-store provenance linking SQLite Chunks to Qdrant persistent vector point IDs."""

    __tablename__ = "vector_references"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="CASCADE"),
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
    collection_name: Mapped[str] = mapped_column(String(128), nullable=False)
    qdrant_point_id: Mapped[str] = mapped_column(String(64), nullable=False)
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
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
            name="uq_vector_references_col_point",
        ),
        Index(
            "ix_vector_refs_src_gen_status",
            "source_id",
            "content_generation",
            "index_status",
        ),
        Index("ix_vector_refs_kb_status", "knowledge_base_id", "index_status"),
        CheckConstraint("content_generation >= 1", name="vector_ref_gen_positive"),
        CheckConstraint("dimension > 0", name="vector_ref_dim_positive"),
    )
