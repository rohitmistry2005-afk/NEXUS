"""Pydantic schemas for Phase 5 conversations, chat, streaming cancellation, and citations."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ConversationCreate(BaseModel):
    knowledge_base_id: UUID
    title: str = Field(default="New Conversation", min_length=1, max_length=255)


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    status: str | None = Field(default=None, max_length=32)


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_base_id: UUID
    title: str
    status: str
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None = None


class CitationSummaryResponse(BaseModel):
    citation_id: UUID
    message_id: UUID
    evidence_id: str
    modality: str = "text"
    source_id: UUID | None = None
    chunk_id: UUID | None = None
    visual_asset_id: UUID | None = None
    structured_table_id: UUID | None = None
    structured_query_run_id: UUID | None = None
    cell_references: list[dict[str, Any]] | None = None
    audio_asset_id: UUID | None = None
    audio_transcript_id: UUID | None = None
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None
    video_asset_id: UUID | None = None
    video_frame_id: UUID | None = None
    video_timestamp_ms: int | None = None
    video_end_ms: int | None = None
    display_range: str | None = None
    filename: str
    content_generation: int
    index_generation: int
    page_number: int | None = None
    location: dict[str, Any] = Field(default_factory=dict)
    content_unit_ids: list[str] = Field(default_factory=list)
    excerpt: str | None = None
    similarity_score: float
    availability_status: str
    extraction_method: str | None = None
    coordinate_space: str | None = None
    model_revision: str | None = None
    created_at: datetime


class CitationDetailResponse(CitationSummaryResponse):
    conversation_id: UUID
    knowledge_base_id: str
    content_hash: str


class MessageResponse(BaseModel):
    id: UUID
    conversation_id: UUID
    role: str
    content: str
    sequence_index: int
    status: str
    generation_mode: str | None = None
    provider: str | None = None
    model_identifier: str | None = None
    request_id: str | None = None
    citations: list[CitationSummaryResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ChatRequest(BaseModel):
    knowledge_base_id: UUID
    conversation_id: UUID | None = None
    request_id: str | None = Field(default=None, min_length=1, max_length=64)
    question: str = Field(..., min_length=1, max_length=2000)
    source_ids: list[UUID] | None = None
    provider: str = Field(default="local", max_length=32)
    allow_external_generation: bool = False
    include_visual_evidence: bool = True
    allow_external_visual_generation: bool = False
    include_structured_evidence: bool = True
    allow_external_structured_generation: bool = False
    include_audio_evidence: bool = True
    allow_external_audio_transcript_generation: bool = False
    include_video_evidence: bool = True
    allow_external_video_generation: bool = False
    include_graph_evidence: bool = True
    enable_multimodal_reasoning: bool | None = None
    retrieval_mode: Literal["auto", "hybrid", "dense", "lexical"] | None = None
    top_k: int = Field(default=5, ge=1, le=50)


class ChatResponse(BaseModel):
    request_id: str
    generation_run_id: UUID
    conversation_id: UUID
    knowledge_base_id: UUID
    user_message_id: UUID | None = None
    message_id: UUID | None = None
    status: str
    answer: str
    provider: str
    generation_mode: str
    retrieval_mode: str = "hybrid"
    routed_intent: str | None = None
    routed_strategy: str | None = None
    routing_confidence: float | None = None
    routing_complexity: str | None = None
    routing_resource_degraded: bool = False
    routing_decision: dict[str, Any] | None = None
    reasoning_mode: str | None = None
    verification_status: str | None = None
    cross_modal_conflict_count: int = 0
    modalities_used: list[str] = Field(default_factory=list)
    verification_report: dict[str, Any] | None = None
    model: str | None = None
    citations: list[CitationSummaryResponse] = Field(default_factory=list)
    grounding_status: str
    external_data_transmitted: bool
    external_visual_authorized: bool = False
    visual_evidence_count: int = 0
    external_image_payload_bytes: int = 0
    external_structured_authorized: bool = False
    structured_evidence_count: int = 0
    external_structured_payload_bytes: int = 0
    analytical_query_run_id: UUID | None = None
    external_audio_transcript_authorized: bool = False
    audio_evidence_count: int = 0
    external_audio_payload_bytes: int = 0
    external_video_authorized: bool = False
    video_frame_evidence_count: int = 0
    video_speech_evidence_count: int = 0
    video_ocr_evidence_count: int = 0
    external_video_payload_bytes: int = 0
    external_transmission_status: str = "NOT_AUTHORIZED"
    external_attempts_count: int = 0
    external_retries_count: int = 0
    token_estimation_method: str | None = None
    fallback_reason: str | None = None
    usage: dict[str, int | None]
    timings: dict[str, float | None]
    warnings: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None


class ChatCancelRequest(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: UUID | None = None


class GenerationRunResponse(BaseModel):
    id: UUID
    conversation_id: UUID
    request_id: str
    user_message_id: UUID | None = None
    assistant_message_id: UUID | None = None
    provider: str
    model_identifier: str | None = None
    generation_mode: str
    retrieval_mode: str = "hybrid"
    routed_intent: str | None = None
    routed_strategy: str | None = None
    routing_confidence: float | None = None
    routing_complexity: str | None = None
    routing_resource_degraded: bool = False
    reasoning_mode: str | None = None
    verification_status: str | None = None
    cross_modal_conflict_count: int = 0
    modalities_used: list[str] = Field(default_factory=list)
    prompt_template_version: str
    status: str
    retrieved_candidate_count: int
    selected_evidence_count: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    total_latency_ms: float | None = None
    validation_status: str | None = None
    external_transmission_authorized: bool
    external_visual_authorized: bool = False
    visual_evidence_count: int = 0
    external_image_payload_bytes: int = 0
    external_structured_authorized: bool = False
    structured_evidence_count: int = 0
    external_structured_payload_bytes: int = 0
    analytical_query_run_id: UUID | None = None
    external_audio_transcript_authorized: bool = False
    audio_evidence_count: int = 0
    external_audio_payload_bytes: int = 0
    external_video_authorized: bool = False
    video_frame_evidence_count: int = 0
    video_speech_evidence_count: int = 0
    video_ocr_evidence_count: int = 0
    transmission_status: str = "NOT_AUTHORIZED"
    provider_attempts_count: int = 0
    provider_retries_count: int = 0
    transmitted_evidence_count: int = 0
    token_estimation_method: str | None = None
    fallback_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
