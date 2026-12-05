"""Provider-independent contracts for grounded text and extractive generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ProviderAvailabilityStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNCONFIGURED = "UNCONFIGURED"
    DISABLED = "DISABLED"
    UNAVAILABLE = "UNAVAILABLE"


class StructuredClaim(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list)


class StructuredGenerationPayload(BaseModel):
    """Strict structured output validated regardless of generation provider."""

    answer: str = Field(..., min_length=1, max_length=16000)
    claims: list[StructuredClaim] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PromptEvidence:
    """Minimal server-verified evidence block passed into prompt/generation."""

    evidence_id: str
    source_id: str
    chunk_id: str
    source_filename: str
    content_generation: int
    chunk_content_hash: str
    text: str
    score: float
    page_number: int | None = None
    heading_path: list[str] = field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class PromptVisualEvidence:
    """Bounded derivative visual evidence record passed into multimodal generation."""

    evidence_id: str
    visual_asset_id: str
    source_id: str
    source_filename: str
    asset_type: str
    media_type: str
    width: int
    height: int
    content_generation: int
    visual_index_generation: int
    image_hash: str
    score: float
    derivative_storage_reference: str
    page_number: int | None = None
    bounding_box: list[float] | None = None
    coordinate_space: str = "IMAGE_PIXELS"
    ocr_text_preview: str | None = None
    nearby_text: str | None = None
    model_revision: str = ""


@dataclass(frozen=True)
class PromptStructuredEvidence:
    """Bounded structured table schema, computed query outcome, & cell refs for generation."""

    evidence_id: str
    table_id: str
    source_id: str
    source_filename: str
    table_name: str
    content_generation: int
    index_generation: int
    row_count: int
    column_count: int
    score: float
    sheet_name: str | None = None
    source_page_number: int | None = None
    extraction_method: str = "CSV_PARSER"
    schema_summary: str = ""
    sample_rows: list[dict[str, Any]] = field(default_factory=list)
    query_run_id: str | None = None
    query_plan: dict[str, Any] | None = None
    computed_summary: dict[str, Any] = field(default_factory=dict)
    computed_rows: list[dict[str, Any]] = field(default_factory=list)
    cell_citations: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class PromptAudioEvidence:
    """Server-owned timestamped audio transcript evidence unit for prompt injection."""

    evidence_id: str
    audio_asset_id: str
    transcript_id: str
    source_id: str
    chunk_id: str | None
    source_filename: str
    content_generation: int
    index_generation: int
    content_hash: str
    start_ms: int
    end_ms: int
    display_range: str
    text: str
    score: float
    segment_ids: list[str] = field(default_factory=list)
    language: str | None = None
    model_id: str | None = None
    model_revision: str | None = None
    timing_provenance: str | None = None
    processing_completeness: str = "FULL"


@dataclass(frozen=True)
class PromptVideoFrameEvidence:
    """Server-owned bounded video keyframe PNG derivative & timestamp for generation."""

    evidence_id: str
    video_asset_id: str
    video_frame_id: str
    visual_asset_id: str | None
    source_id: str
    source_filename: str
    frame_index: int
    timestamp_ms: int
    display_timestamp: str
    media_type: str
    width: int
    height: int
    content_generation: int
    visual_index_generation: int
    image_hash: str
    score: float
    derivative_storage_reference: str
    extraction_reason: str = "interval"
    ocr_text_preview: str | None = None
    timing_provenance: str | None = None
    model_revision: str = ""


@dataclass(frozen=True)
class PromptVideoSpeechEvidence:
    """Server-owned timestamped video speech excerpt (never raw audio) for generation."""

    evidence_id: str
    video_asset_id: str
    audio_asset_id: str
    transcript_id: str
    source_id: str
    chunk_id: str | None
    source_filename: str
    content_generation: int
    index_generation: int
    content_hash: str
    start_ms: int
    end_ms: int
    display_range: str
    text: str
    score: float
    segment_ids: list[str] = field(default_factory=list)
    language: str | None = None
    model_id: str | None = None
    model_revision: str | None = None
    timing_provenance: str | None = None
    processing_completeness: str = "COMPLETE"


@dataclass(frozen=True)
class PromptVideoOcrEvidence:
    """Server-owned timestamped on-frame OCR text unit for video grounding."""

    evidence_id: str
    video_asset_id: str
    video_frame_id: str
    frame_index: int
    source_id: str
    chunk_id: str | None
    source_filename: str
    content_generation: int
    index_generation: int
    content_hash: str
    timestamp_ms: int
    display_timestamp: str
    text: str
    score: float
    visual_asset_id: str | None = None
    timing_provenance: str | None = None
    processing_completeness: str = "COMPLETE"


@dataclass(frozen=True)
class GenerationRequest:
    """Provider-independent generation invocation request."""

    request_id: str
    model: str | None
    system_instructions: str
    question: str
    conversation_history: list[dict[str, str]]
    evidences: list[PromptEvidence]
    max_output_tokens: int
    timeout_seconds: int
    correlation_id: str | None = None
    temperature: float = 0.1
    visual_evidences: list[PromptVisualEvidence] = field(default_factory=list)
    allow_external_visual: bool = False
    structured_evidences: list[PromptStructuredEvidence] = field(default_factory=list)
    allow_external_structured: bool = False
    audio_evidences: list[PromptAudioEvidence] = field(default_factory=list)
    allow_external_audio_transcript: bool = False
    video_frame_evidences: list[PromptVideoFrameEvidence] = field(default_factory=list)
    video_speech_evidences: list[PromptVideoSpeechEvidence] = field(default_factory=list)
    video_ocr_evidences: list[PromptVideoOcrEvidence] = field(default_factory=list)
    allow_external_video: bool = False


@dataclass
class GenerationResponse:
    """Provider-independent normalized response with nullable real token accounting."""

    content: str
    structured_payload: StructuredGenerationPayload | None
    provider: str
    model_identifier: str | None
    generation_mode: str
    finish_reason: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    attempts_made: int = 0
    retries_made: int = 0
    transmission_status: str = "NOT_AUTHORIZED"
    transmitted_categories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
