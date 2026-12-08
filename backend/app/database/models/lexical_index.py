"""SQLAlchemy ORM model for Phase 10 SQLite FTS5 lexical index health & sync state."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LexicalIndexState(Base):
    """Per-source lifecycle tracking for the persistent SQLite FTS5 lexical index."""

    __tablename__ = "lexical_index_states"

    source_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="CASCADE"),
        primary_key=True,
    )
    knowledge_base_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    active_content_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    indexed_chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    index_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="READY", index=True
    )
    tokenizer_name: Mapped[str] = mapped_column(
        String(32), nullable=False, default="unicode61", server_default=text("'unicode61'")
    )
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    __table_args__ = (
        CheckConstraint("active_content_generation >= 0", name="lex_idx_gen_non_negative"),
        CheckConstraint("indexed_chunk_count >= 0", name="lex_idx_count_non_negative"),
        Index("ix_lexical_index_states_kb_status", "knowledge_base_id", "index_status"),
    )
