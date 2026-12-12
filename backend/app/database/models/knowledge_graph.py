"""SQLAlchemy ORM models for the Phase 12 SQLite-backed Knowledge Graph Engine."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class KGEntity(Base):
    """Canonicalized KB-scoped knowledge graph entity node."""

    __tablename__ = "kg_entities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    )
    canonical_name: Mapped[str] = mapped_column(String(256), nullable=False)
    normalized_key: Mapped[str] = mapped_column(String(256), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    aliases_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint(
            "knowledge_base_id",
            "normalized_key",
            "entity_type",
            name="uq_kg_entities_kb_norm_type",
        ),
        Index("ix_kg_entities_kb_norm", "knowledge_base_id", "normalized_key"),
        Index("ix_kg_entities_kb_type", "knowledge_base_id", "entity_type"),
    )


class KGEntityMention(Base):
    """Chunk-level and modality-preserving entity provenance record."""

    __tablename__ = "kg_entity_mentions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    )
    entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("kg_entities.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
    )
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    modality: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    surface_form: Mapped[str] = mapped_column(String(256), nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.85)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        Index("ix_kg_mentions_kb_source", "knowledge_base_id", "source_id"),
        Index("ix_kg_mentions_kb_chunk", "knowledge_base_id", "chunk_id"),
        Index("ix_kg_mentions_entity", "entity_id"),
    )


class KGRelation(Base):
    """Directed typed edge between two canonical KB-scoped entities."""

    __tablename__ = "kg_relations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("kg_entities.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_entity_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("kg_entities.id", ondelete="CASCADE"),
        nullable=False,
    )
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint(
            "knowledge_base_id",
            "source_entity_id",
            "target_entity_id",
            "relation_type",
            name="uq_kg_relations_kb_src_tgt_type",
        ),
        Index("ix_kg_relations_src_type", "source_entity_id", "relation_type"),
        Index("ix_kg_relations_tgt_type", "target_entity_id", "relation_type"),
        Index("ix_kg_relations_kb", "knowledge_base_id"),
    )


class KGRelationEvidence(Base):
    """Provenance evidence linking a directed KGRelation back to a specific Chunk/generation."""

    __tablename__ = "kg_relation_evidence"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    )
    relation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("kg_relations.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
    )
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    modality: Mapped[str] = mapped_column(String(32), nullable=False, default="document")
    evidence_snippet: Mapped[str] = mapped_column(String(512), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        Index("ix_kg_rel_ev_kb_source", "knowledge_base_id", "source_id"),
        Index("ix_kg_rel_ev_kb_chunk", "knowledge_base_id", "chunk_id"),
        Index("ix_kg_rel_ev_relation", "relation_id"),
    )
