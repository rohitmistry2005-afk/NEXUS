"""Typed contracts for Phase 13 Multimodal Reasoning & Cross-Modal Evidence Verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal


class VerificationStatus(StrEnum):
    """Overall verification outcome across modalities and sources."""

    CORROBORATED = "CORROBORATED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONFLICTING = "CONFLICTING"
    INSUFFICIENT = "INSUFFICIENT"


class ConflictType(StrEnum):
    """Specific category of detected cross-modal discrepancy."""

    NUMERICAL_MISMATCH = "NUMERICAL_MISMATCH"
    FACTUAL_CONFLICT = "FACTUAL_CONFLICT"
    TEMPORAL_MISMATCH = "TEMPORAL_MISMATCH"


@dataclass(frozen=True)
class SubQueryStep:
    step_index: int
    target_modality: str
    sub_query: str
    entity_seeds: list[str] = field(default_factory=list)
    priority: int = 1
    activated: bool = True
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "target_modality": self.target_modality,
            "sub_query": self.sub_query,
            "entity_seeds": list(self.entity_seeds),
            "priority": self.priority,
            "activated": self.activated,
            "skipped_reason": self.skipped_reason,
        }


@dataclass(frozen=True)
class ExtractedMetricClaim:
    claim_key: str
    metric_label: str
    decimal_value: Decimal | None
    raw_value: str
    unit: str
    polarity: str
    state_token: str | None
    source_id: str
    source_filename: str
    evidence_id: str
    modality: str
    snippet: str
    entity_keys: list[str] = field(default_factory=list)
    timestamp_ms: int | None = None


@dataclass(frozen=True)
class CrossModalLink:
    link_type: Literal["entity", "temporal", "metric"]
    shared_key: str
    side_a_evidence_id: str
    side_a_modality: str
    side_a_source_id: str
    side_b_evidence_id: str
    side_b_modality: str
    side_b_source_id: str
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_type": self.link_type,
            "shared_key": self.shared_key,
            "side_a_evidence_id": self.side_a_evidence_id,
            "side_a_modality": self.side_a_modality,
            "side_a_source_id": self.side_a_source_id,
            "side_b_evidence_id": self.side_b_evidence_id,
            "side_b_modality": self.side_b_modality,
            "side_b_source_id": self.side_b_source_id,
            "score": round(float(self.score), 4),
        }


@dataclass(frozen=True)
class CrossModalConflict:
    conflict_id: str
    claim_key: str
    conflict_type: ConflictType
    severity: Literal["LOW", "MEDIUM", "HIGH"]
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "claim_key": self.claim_key,
            "conflict_type": self.conflict_type.value,
            "severity": self.severity,
            "side_a_modality": self.side_a_modality,
            "side_a_source_id": self.side_a_source_id,
            "side_a_evidence_id": self.side_a_evidence_id,
            "side_a_value": self.side_a_value,
            "side_a_citation": self.side_a_citation,
            "side_b_modality": self.side_b_modality,
            "side_b_source_id": self.side_b_source_id,
            "side_b_evidence_id": self.side_b_evidence_id,
            "side_b_value": self.side_b_value,
            "side_b_citation": self.side_b_citation,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class CorroboratedClaim:
    claim_key: str
    statement: str
    modalities: list[str]
    source_ids: list[str]
    evidence_ids: list[str]
    agreed_value: str | None = None
    confidence: float = 0.9

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_key": self.claim_key,
            "statement": self.statement,
            "modalities": list(self.modalities),
            "source_ids": list(self.source_ids),
            "evidence_ids": list(self.evidence_ids),
            "agreed_value": self.agreed_value,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class CrossModalVerificationReport:
    status: VerificationStatus
    confidence: float
    sub_queries: list[SubQueryStep] = field(default_factory=list)
    corroborated_claims: list[CorroboratedClaim] = field(default_factory=list)
    conflicts: list[CrossModalConflict] = field(default_factory=list)
    cross_modal_links: list[CrossModalLink] = field(default_factory=list)
    modalities_covered: list[str] = field(default_factory=list)
    missing_requested_modalities: list[str] = field(default_factory=list)
    abstention_reason: str | None = None
    verification_ms: float = 0.0
    loaded_neural_models: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "confidence": round(float(self.confidence), 4),
            "sub_queries": [s.to_dict() for s in self.sub_queries],
            "corroborated_claims": [c.to_dict() for c in self.corroborated_claims],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "cross_modal_links": [lnk.to_dict() for lnk in self.cross_modal_links],
            "modalities_covered": list(self.modalities_covered),
            "missing_requested_modalities": list(self.missing_requested_modalities),
            "abstention_reason": self.abstention_reason,
            "verification_ms": self.verification_ms,
            "loaded_neural_models": self.loaded_neural_models,
        }
