"""Pydantic schemas for Phase 11 ML query intent classification and intelligent routing API."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class RoutingAnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    knowledge_base_id: UUID | None = None
    explicit_retrieval_mode: Literal["auto", "hybrid", "dense", "lexical"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    include_visual: bool = True
    include_structured: bool = True
    include_audio: bool = True
    include_video: bool = True


class RoutingSecondaryIntentSchema(BaseModel):
    intent: str
    confidence: float


class RoutingDecisionResponse(BaseModel):
    predicted_intent: str
    confidence: float
    secondary_intents: list[RoutingSecondaryIntentSchema] = Field(default_factory=list)
    intent_probabilities: dict[str, float] = Field(default_factory=dict)
    target_modalities: list[str] = Field(default_factory=list)
    complexity: str
    chosen_strategy: str
    effective_retrieval_mode: str
    recommended_top_k: int
    recommended_candidate_multiplier: int
    recommended_dense_weight: float
    recommended_bm25_weight: float
    activate_structured: bool
    activate_visual: bool
    activate_audio: bool
    activate_video: bool
    low_confidence_fallback: bool = False
    override_applied: bool = False
    override_mode: str | None = None
    resource_degraded: bool = False
    degradation_reason: str | None = None
    fallback_reason: str | None = None
    inventory_adjusted: bool = False
    inventory_adjustment_reason: str | None = None
    kb_inventory: dict[str, Any] = Field(default_factory=dict)
    feature_breakdown: dict[str, Any] = Field(default_factory=dict)
    classifier_version: str = "nexus-intent-clf-v1"
    routing_latency_ms: float = 0.0
