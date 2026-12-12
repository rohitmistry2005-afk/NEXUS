"""Typed contracts for ML query intent classification, complexity, and intelligent routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal


class QueryIntent(StrEnum):
    """Canonical query intent taxonomy for NEXUS retrieval and execution routing."""

    FACTUAL_LOOKUP = "FACTUAL_LOOKUP"
    EXACT_IDENTIFIER = "EXACT_IDENTIFIER"
    NUMERICAL_ANALYTICS = "NUMERICAL_ANALYTICS"
    VISUAL_SEARCH = "VISUAL_SEARCH"
    AUDIO_TEMPORAL = "AUDIO_TEMPORAL"
    VIDEO_TEMPORAL = "VIDEO_TEMPORAL"
    COMPARATIVE_SYNTHESIS = "COMPARATIVE_SYNTHESIS"
    GENERAL_SEMANTIC = "GENERAL_SEMANTIC"


class QueryComplexity(StrEnum):
    """Estimated query complexity tier controlling candidate budgets and context sizing."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RetrievalStrategy(StrEnum):
    """Execution strategy selected by IntelligentQueryRouter."""

    LEXICAL_ONLY = "LEXICAL_ONLY"
    DENSE_ONLY = "DENSE_ONLY"
    HYBRID = "HYBRID"
    STRUCTURED_ANALYTICS = "STRUCTURED_ANALYTICS"
    VISUAL_RETRIEVAL = "VISUAL_RETRIEVAL"
    AUDIO_RETRIEVAL = "AUDIO_RETRIEVAL"
    VIDEO_RETRIEVAL = "VIDEO_RETRIEVAL"
    MULTIMODAL_HYBRID = "MULTIMODAL_HYBRID"


@dataclass(frozen=True)
class KBInventorySnapshot:
    """Lightweight active-asset inventory for a scoped knowledge base."""

    knowledge_base_id: str | None = None
    has_text_chunks: bool = True
    text_chunk_count: int = 0
    has_tables: bool = False
    table_count: int = 0
    has_visuals: bool = False
    visual_count: int = 0
    has_audio: bool = False
    audio_count: int = 0
    has_video: bool = False
    video_count: int = 0

    @property
    def has_multimodal_assets(self) -> bool:
        return bool(self.has_tables or self.has_visuals or self.has_audio or self.has_video)

    def to_dict(self) -> dict[str, Any]:
        return {
            "knowledge_base_id": self.knowledge_base_id,
            "has_text_chunks": self.has_text_chunks,
            "text_chunk_count": self.text_chunk_count,
            "has_tables": self.has_tables,
            "table_count": self.table_count,
            "has_visuals": self.has_visuals,
            "visual_count": self.visual_count,
            "has_audio": self.has_audio,
            "audio_count": self.audio_count,
            "has_video": self.has_video,
            "video_count": self.video_count,
            "has_multimodal_assets": self.has_multimodal_assets,
        }


@dataclass(frozen=True)
class ExtractedQueryFeatures:
    """Deterministic linguistic, structural, and modality feature breakdown of a query."""

    token_count: int
    char_count: int
    clause_count: int
    has_exact_identifier: bool
    identifier_count: int
    has_math_or_aggregation: bool
    math_keyword_count: int
    has_temporal_cue: bool
    has_clock_timestamp: bool
    has_visual_cue: bool
    has_audio_cue: bool
    has_video_cue: bool
    has_comparative_cue: bool
    has_factual_wh_cue: bool
    has_semantic_how_why_cue: bool
    uppercase_acronym_count: int
    numeric_token_count: int
    question_mark_count: int
    matched_identifiers: tuple[str, ...] = ()

    @staticmethod
    def feature_names() -> tuple[str, ...]:
        return (
            "norm_token_count",
            "norm_clause_count",
            "has_exact_identifier",
            "norm_identifier_count",
            "has_math_or_aggregation",
            "norm_math_keyword_count",
            "has_temporal_cue",
            "has_clock_timestamp",
            "has_visual_cue",
            "has_audio_cue",
            "has_video_cue",
            "has_comparative_cue",
            "has_factual_wh_cue",
            "has_semantic_how_why_cue",
            "norm_acronym_count",
            "norm_numeric_count",
        )

    def to_vector(self) -> list[float]:
        """Return bounded deterministic numeric feature vector aligned with feature_names()."""
        return [
            min(1.0, self.token_count / 32.0),
            min(1.0, self.clause_count / 5.0),
            1.0 if self.has_exact_identifier else 0.0,
            min(1.0, self.identifier_count / 4.0),
            1.0 if self.has_math_or_aggregation else 0.0,
            min(1.0, self.math_keyword_count / 4.0),
            1.0 if self.has_temporal_cue else 0.0,
            1.0 if self.has_clock_timestamp else 0.0,
            1.0 if self.has_visual_cue else 0.0,
            1.0 if self.has_audio_cue else 0.0,
            1.0 if self.has_video_cue else 0.0,
            1.0 if self.has_comparative_cue else 0.0,
            1.0 if self.has_factual_wh_cue else 0.0,
            1.0 if self.has_semantic_how_why_cue else 0.0,
            min(1.0, self.uppercase_acronym_count / 4.0),
            min(1.0, self.numeric_token_count / 5.0),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_count": self.token_count,
            "char_count": self.char_count,
            "clause_count": self.clause_count,
            "has_exact_identifier": self.has_exact_identifier,
            "identifier_count": self.identifier_count,
            "has_math_or_aggregation": self.has_math_or_aggregation,
            "math_keyword_count": self.math_keyword_count,
            "has_temporal_cue": self.has_temporal_cue,
            "has_clock_timestamp": self.has_clock_timestamp,
            "has_visual_cue": self.has_visual_cue,
            "has_audio_cue": self.has_audio_cue,
            "has_video_cue": self.has_video_cue,
            "has_comparative_cue": self.has_comparative_cue,
            "has_factual_wh_cue": self.has_factual_wh_cue,
            "has_semantic_how_why_cue": self.has_semantic_how_why_cue,
            "uppercase_acronym_count": self.uppercase_acronym_count,
            "numeric_token_count": self.numeric_token_count,
            "question_mark_count": self.question_mark_count,
            "matched_identifiers": list(self.matched_identifiers),
        }


@dataclass(frozen=True)
class IntentPrediction:
    """Output from the CPU-only lightweight intent classifier."""

    intent: QueryIntent
    confidence: float
    secondary_intents: list[tuple[str, float]]
    probabilities: dict[str, float]
    features: ExtractedQueryFeatures
    latency_ms: float
    classifier_version: str = "nexus-intent-clf-v1"


@dataclass
class RoutingDecision:
    """Complete deterministic, auditable routing plan selected prior to heavy retrieval."""

    predicted_intent: QueryIntent
    confidence: float
    secondary_intents: list[tuple[str, float]]
    intent_probabilities: dict[str, float]
    target_modalities: list[str]
    complexity: QueryComplexity
    chosen_strategy: RetrievalStrategy
    effective_retrieval_mode: Literal["hybrid", "dense", "lexical"]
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
    kb_inventory: dict[str, Any] = field(default_factory=dict)
    feature_breakdown: dict[str, Any] = field(default_factory=dict)
    classifier_version: str = "nexus-intent-clf-v1"
    routing_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_intent": self.predicted_intent.value,
            "confidence": round(float(self.confidence), 4),
            "secondary_intents": [
                {"intent": intent_name, "confidence": round(float(score), 4)}
                for intent_name, score in self.secondary_intents
            ],
            "intent_probabilities": {
                k: round(float(v), 4) for k, v in self.intent_probabilities.items()
            },
            "target_modalities": list(self.target_modalities),
            "complexity": self.complexity.value,
            "chosen_strategy": self.chosen_strategy.value,
            "effective_retrieval_mode": self.effective_retrieval_mode,
            "recommended_top_k": self.recommended_top_k,
            "recommended_candidate_multiplier": self.recommended_candidate_multiplier,
            "recommended_dense_weight": self.recommended_dense_weight,
            "recommended_bm25_weight": self.recommended_bm25_weight,
            "activate_structured": self.activate_structured,
            "activate_visual": self.activate_visual,
            "activate_audio": self.activate_audio,
            "activate_video": self.activate_video,
            "low_confidence_fallback": self.low_confidence_fallback,
            "override_applied": self.override_applied,
            "override_mode": self.override_mode,
            "resource_degraded": self.resource_degraded,
            "degradation_reason": self.degradation_reason,
            "fallback_reason": self.fallback_reason,
            "inventory_adjusted": self.inventory_adjusted,
            "inventory_adjustment_reason": self.inventory_adjustment_reason,
            "kb_inventory": self.kb_inventory,
            "feature_breakdown": self.feature_breakdown,
            "classifier_version": self.classifier_version,
            "routing_latency_ms": round(float(self.routing_latency_ms), 3),
        }
