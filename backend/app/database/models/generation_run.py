"""GenerationRun and GenerationEvidence ORM models for RAG auditability and recovery."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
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


class GenerationRun(Base):
    """Persistent execution lifecycle record for each RAG generation request."""

    __tablename__ = "generation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    user_message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    assistant_message_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_identifier: Mapped[str | None] = mapped_column(String(128), nullable=True)
    generation_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    retrieval_mode: Mapped[str] = mapped_column(
        String(32), nullable=False, default="hybrid", server_default="hybrid"
    )
    routed_intent: Mapped[str | None] = mapped_column(String(48), nullable=True)
    routed_strategy: Mapped[str | None] = mapped_column(String(48), nullable=True)
    routing_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    routing_complexity: Mapped[str | None] = mapped_column(String(16), nullable=True)
    routing_resource_degraded: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    reasoning_mode: Mapped[str | None] = mapped_column(String(48), nullable=True)
    verification_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cross_modal_conflict_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    modalities_used_json: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    prompt_template_version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING", index=True)
    retrieved_candidate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    selected_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    retrieval_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    generation_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    validation_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    external_transmission_authorized: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    transmission_status: Mapped[str] = mapped_column(
        String(48), nullable=False, default="NOT_AUTHORIZED"
    )
    provider_attempts_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    provider_retries_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    transmitted_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_visual_authorized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    visual_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_image_payload_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_structured_authorized: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    structured_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_structured_payload_bytes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    external_audio_transcript_authorized: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    audio_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_audio_payload_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    external_video_authorized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    video_frame_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    video_speech_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    video_ocr_evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    analytical_query_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    token_estimation_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    fallback_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint("retrieved_candidate_count >= 0", name="gen_run_retrieved_non_negative"),
        CheckConstraint("selected_evidence_count >= 0", name="gen_run_selected_non_negative"),
    )


class GenerationEvidence(Base):
    """Links selected evidence pieces supplied to a specific GenerationRun without blob bloat."""

    __tablename__ = "generation_evidences"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    generation_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("generation_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_identifier: Mapped[str] = mapped_column(String(16), nullable=False)
    source_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("sources.id", ondelete="SET NULL"),
        nullable=True,
    )
    chunk_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("chunks.id", ondelete="SET NULL"),
        nullable=True,
    )
    modality: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    visual_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("visual_assets.id", ondelete="SET NULL"),
        nullable=True,
    )
    content_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    selected_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    was_cited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    __table_args__ = (
        UniqueConstraint(
            "generation_run_id",
            "evidence_identifier",
            name="uq_gen_evidence_run_eid",
        ),
    )
