"""Pydantic schemas for Phase 12 Knowledge Graph endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from backend.app.schemas.vector import SemanticSearchHitResponse


class GraphStatsResponse(BaseModel):
    knowledge_base_id: UUID | None = None
    entities_count: int = 0
    relations_count: int = 0
    mentions_count: int = 0
    relation_evidence_count: int = 0
    mentions_by_modality: dict[str, int] = Field(default_factory=dict)
    entities_by_type: dict[str, int] = Field(default_factory=dict)
    loaded_neural_models: int = 0


class GraphEntityResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    canonical_name: str
    normalized_key: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)
    mention_count: int = 0
    first_seen_at: datetime
    updated_at: datetime


class GraphEntityListResponse(BaseModel):
    knowledge_base_id: UUID
    total: int
    offset: int
    limit: int
    items: list[GraphEntityResponse] = Field(default_factory=list)


class GraphNodeSchema(BaseModel):
    entity_id: UUID
    canonical_name: str
    normalized_key: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)
    mention_count: int = 0
    hop_distance: int = 0
    is_seed: bool = False


class GraphEdgeSchema(BaseModel):
    relation_id: UUID
    source_entity_id: UUID
    source_name: str
    target_entity_id: UUID
    target_name: str
    relation_type: str
    confidence: float
    evidence_count: int = 0
    hop_depth: int = 1
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)


class GraphPathSchema(BaseModel):
    nodes: list[str] = Field(default_factory=list)
    node_ids: list[str] = Field(default_factory=list)
    edges: list[str] = Field(default_factory=list)
    hops: int
    confidence: float
    supporting_chunk_ids: list[str] = Field(default_factory=list)


class GraphNeighborsResponse(BaseModel):
    entity: GraphEntityResponse
    knowledge_base_id: UUID
    max_hops: int
    hops_executed: int
    truncated_by_budget: bool
    traversal_ms: float
    nodes: list[GraphNodeSchema] = Field(default_factory=list)
    edges: list[GraphEdgeSchema] = Field(default_factory=list)
    paths: list[GraphPathSchema] = Field(default_factory=list)
    loaded_neural_models: int = 0


class GraphQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    knowledge_base_id: UUID
    source_ids: list[UUID] | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    max_hops: int | None = Field(default=None, ge=1, le=3)
    max_nodes: int | None = Field(default=None, ge=1, le=250)
    max_edges: int | None = Field(default=None, ge=1, le=500)
    seed_entity_ids: list[UUID] | None = None


class GraphQueryResponse(BaseModel):
    query: str
    knowledge_base_id: UUID
    seed_entities: list[GraphNodeSchema] = Field(default_factory=list)
    nodes: list[GraphNodeSchema] = Field(default_factory=list)
    edges: list[GraphEdgeSchema] = Field(default_factory=list)
    paths: list[GraphPathSchema] = Field(default_factory=list)
    evidences: list[SemanticSearchHitResponse] = Field(default_factory=list)
    hops_executed: int = 0
    truncated_by_budget: bool = False
    traversal_ms: float = 0.0
    loaded_neural_models: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
