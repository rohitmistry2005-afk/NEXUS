"""ORM model for privacy-safe Phase 11 ML query routing audit records."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class RoutingDecisionRecord(Base):
    """Stores non-sensitive Phase 11 ML classification & resource-aware routing decisions."""

    __tablename__ = "routing_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    knowledge_base_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    generation_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("generation_runs.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    predicted_intent: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    chosen_strategy: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    effective_retrieval_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    complexity: Mapped[str] = mapped_column(String(16), nullable=False)
    target_modalities_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    low_confidence_fallback: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    override_applied: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    resource_degraded: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    degradation_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
    inventory_adjusted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    classifier_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="nexus-intent-clf-v1"
    )
    routing_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    feature_summary_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        Index("ix_routing_decisions_kb_intent", "knowledge_base_id", "predicted_intent"),
    )
