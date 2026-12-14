"""Pydantic schemas for Phase 13 Multimodal Reasoning & Evidence Verification API."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class SubQueryStepSchema(BaseModel):
    step_index: int
    target_modality: str
    sub_query: str
    entity_seeds: list[str] = Field(default_factory=list)
    priority: int = 1
    activated: bool = True
    skipped_reason: str | None = None


class CrossModalLinkSchema(BaseModel):
    link_type: str
    shared_key: str
    side_a_evidence_id: str
    side_a_modality: str
    side_a_source_id: str
    side_b_evidence_id: str
    side_b_modality: str
    side_b_source_id: str
    score: float


class CrossModalConflictSchema(BaseModel):
    conflict_id: str
    claim_key: str
    conflict_type: str
    severity: str
    side_a_modality: str
    side_a_source_id: str
    side_a_evidence_id: str
    side_a_value: str
    side_a_citation: str
    side_b_modality: str
    side_b_source_id: str
    side_b_evidence_id: str
    side_b_value: str
    side_b_citation: str
    explanation: str


class CorroboratedClaimSchema(BaseModel):
    claim_key: str
    statement: str
    modalities: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    agreed_value: str | None = None
    confidence: float


class CrossModalVerificationReportSchema(BaseModel):
    status: str
    confidence: float
    sub_queries: list[SubQueryStepSchema] = Field(default_factory=list)
    corroborated_claims: list[CorroboratedClaimSchema] = Field(default_factory=list)
    conflicts: list[CrossModalConflictSchema] = Field(default_factory=list)
    cross_modal_links: list[CrossModalLinkSchema] = Field(default_factory=list)
    modalities_covered: list[str] = Field(default_factory=list)
    missing_requested_modalities: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    verification_ms: float = 0.0
    loaded_neural_models: int = 0


class ReasoningVerifyRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    knowledge_base_id: UUID
    source_ids: list[UUID] | None = None
    retrieval_mode: str = Field(default="auto")
    top_k: int = Field(default=5, ge=1, le=20)
    include_visual: bool = True
    include_structured: bool = True
    include_audio: bool = True
    include_video: bool = True
    include_graph: bool = True


class ReasoningVerifyResponse(BaseModel):
    query: str
    knowledge_base_id: UUID
    verification_id: UUID
    report: CrossModalVerificationReportSchema
    synthesized_summary: str
    insufficient_evidence: bool = False
    evidences: dict[str, dict[str, Any]] = Field(default_factory=dict)
    loaded_neural_models: int = 0
