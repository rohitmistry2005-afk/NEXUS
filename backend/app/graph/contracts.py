"""Typed contracts for the Phase 12 SQLite-backed Knowledge Graph Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EntityType(StrEnum):
    """Canonical entity types extracted locally without neural NER weights."""

    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    PROJECT = "PROJECT"
    TECHNOLOGY = "TECHNOLOGY"
    DATE = "DATE"
    EVENT = "EVENT"
    CONCEPT = "CONCEPT"
    IDENTIFIER = "IDENTIFIER"
    LOCATION = "LOCATION"


class RelationType(StrEnum):
    """Directed relationship taxonomy linking entities across sources and modalities."""

    WORKS_AT = "WORKS_AT"
    PART_OF = "PART_OF"
    USES = "USES"
    DEPENDS_ON = "DEPENDS_ON"
    AUTHORED_BY = "AUTHORED_BY"
    REFERENCES = "REFERENCES"
    OCCURRED_ON = "OCCURRED_ON"
    LOCATED_IN = "LOCATED_IN"
    RELATED_TO = "RELATED_TO"


@dataclass(frozen=True)
class ExtractedEntity:
    canonical_name: str
    normalized_key: str
    entity_type: EntityType
    surface_form: str
    char_start: int
    char_end: int
    confidence: float
    aliases: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractedRelation:
    source_normalized_key: str
    source_entity_type: EntityType
    source_canonical_name: str
    target_normalized_key: str
    target_entity_type: EntityType
    target_canonical_name: str
    relation_type: RelationType
    evidence_snippet: str
    confidence: float


@dataclass(frozen=True)
class GraphNode:
    entity_id: str
    canonical_name: str
    normalized_key: str
    entity_type: str
    aliases: list[str] = field(default_factory=list)
    mention_count: int = 0
    hop_distance: int = 0
    is_seed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "canonical_name": self.canonical_name,
            "normalized_key": self.normalized_key,
            "entity_type": self.entity_type,
            "aliases": list(self.aliases),
            "mention_count": self.mention_count,
            "hop_distance": self.hop_distance,
            "is_seed": self.is_seed,
        }


@dataclass(frozen=True)
class GraphEdge:
    relation_id: str
    source_entity_id: str
    source_name: str
    target_entity_id: str
    target_name: str
    relation_type: str
    confidence: float
    evidence_count: int = 0
    hop_depth: int = 1
    supporting_chunk_ids: list[str] = field(default_factory=list)
    evidence_snippets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "source_entity_id": self.source_entity_id,
            "source_name": self.source_name,
            "target_entity_id": self.target_entity_id,
            "target_name": self.target_name,
            "relation_type": self.relation_type,
            "confidence": self.confidence,
            "evidence_count": self.evidence_count,
            "hop_depth": self.hop_depth,
            "supporting_chunk_ids": list(self.supporting_chunk_ids),
            "evidence_snippets": list(self.evidence_snippets),
        }


@dataclass(frozen=True)
class GraphPath:
    nodes: list[str]
    node_ids: list[str]
    edges: list[str]
    hops: int
    confidence: float
    supporting_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "node_ids": list(self.node_ids),
            "edges": list(self.edges),
            "hops": self.hops,
            "confidence": round(self.confidence, 4),
            "supporting_chunk_ids": list(self.supporting_chunk_ids),
        }


@dataclass(frozen=True)
class GraphQueryResult:
    query: str
    knowledge_base_id: str
    seed_entities: list[GraphNode]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    paths: list[GraphPath]
    evidences: list[dict[str, Any]]
    hops_executed: int
    truncated_by_budget: bool
    traversal_ms: float
    loaded_neural_models: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "knowledge_base_id": self.knowledge_base_id,
            "seed_entities": [n.to_dict() for n in self.seed_entities],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "paths": [p.to_dict() for p in self.paths],
            "evidences": list(self.evidences),
            "hops_executed": self.hops_executed,
            "truncated_by_budget": self.truncated_by_budget,
            "traversal_ms": self.traversal_ms,
            "loaded_neural_models": self.loaded_neural_models,
        }
