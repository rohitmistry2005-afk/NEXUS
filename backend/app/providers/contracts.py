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
