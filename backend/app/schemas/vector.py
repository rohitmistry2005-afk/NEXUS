"""Pydantic schemas for Phase 4/4.1 embedding, vector inspection, and semantic search APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    force_reindex: bool = False
    priority: int = Field(default=5, ge=1, le=10)


class EmbedJobResponse(BaseModel):
    job_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    job_type: str
    status: str
    priority: int
    content_generation: int
    created_at: datetime


class SourceIndexStatusResponse(BaseModel):
    source_id: UUID
    knowledge_base_id: UUID
    source_status: str
    source_content_generation: int
    chunk_count: int
    collection_name: str
    model_version: str
    index_status: str
    active_indexed_generation: int
    pending_indexed_generation: int | None = None
    last_indexed_chunk_count: int
    is_current_generation_indexed: bool
    vector_counts: dict[str, int]
    last_indexed_at: datetime | None = None
    last_error: str | None = None


class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    file_types: list[str] | None = None
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    require_kb_scope: bool = False
    mode: Literal["dense", "hybrid", "lexical"] = "dense"


class SemanticSearchHitResponse(BaseModel):
    rank: int
    score: float
    chunk_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    source_filename: str
    media_type: str
    file_extension: str
    text: str
    token_count: int
    sequence_index: int
    content_generation: int
    active_index_generation: int = 0
    model_version: str
    model_revision: str = ""
    chunk_content_hash: str = ""
    contributing_content_unit_ids: list[str] = Field(default_factory=list)
    page_number: int | None = None
    paragraph_index: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    bounding_box: dict[str, Any] | list[float] | None = None
    normalized_start_offset: int
    normalized_end_offset: int
    extraction_completeness: str = "COMPLETE"
    ocr_required: bool = False
    processing_warnings: list[str] = Field(default_factory=list)
    qdrant_point_id: str
    modality: str = "document"
    retrieval_mode: str = "dense"
    retrieval_channels: list[str] = Field(default_factory=lambda: ["dense"])
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    graph_hops: int | None = None
    graph_path: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)


class SemanticSearchResponse(BaseModel):
    query: str
    knowledge_base_id: UUID | None = None
    top_k: int
    total_results: int
    total_candidates: int
    filtered_stale_or_orphaned: int
    partial_results: bool = False
    model_version: str
    collection_name: str
    elapsed_ms: float
    retrieval_mode: str = "dense"
    deduplicated_count: int = 0
    results: list[SemanticSearchHitResponse]


class HybridSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["auto", "hybrid", "dense", "lexical"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    file_types: list[str] | None = None
    modalities: list[str] | None = None
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    dense_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    rrf_k: int | None = Field(default=None, ge=1, le=500)
    use_reranker: bool | None = None
    use_deduplication: bool = True
    include_visual: bool = False
    visual_top_k: int = Field(default=3, ge=0, le=20)
    include_tables: bool = False
    table_top_k: int = Field(default=3, ge=0, le=20)
    require_kb_scope: bool = False


class HybridSearchResponse(BaseModel):
    query: str
    mode: str
    retrieval_mode: str
    sanitized_match_expression: str = ""
    knowledge_base_id: UUID | None = None
    top_k: int
    total_results: int
    total_candidates: int
    dense_candidates: int
    lexical_candidates: int
    deduplicated_count: int
    filtered_stale_or_orphaned: int
    rrf_k: int
    reranker_applied: bool
    results: list[SemanticSearchHitResponse]
    visual_results: list[dict[str, Any]] = Field(default_factory=list)
    table_results: list[dict[str, Any]] = Field(default_factory=list)
    timings_ms: dict[str, float]
    routing_decision: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class VectorStatsResponse(BaseModel):
    qdrant: dict[str, Any]
    visual_qdrant: dict[str, Any] | None = None
    sqlite_vector_references: dict[str, int]
    sqlite_visual_vector_references: dict[str, int] = Field(default_factory=dict)
    registered_model_version: str
    registered_visual_model_version: str | None = None
    embedding_model_record: dict[str, Any] | None = None
    visual_model_record: dict[str, Any] | None = None
    model_runtime: dict[str, Any]
    visual_model_runtime: dict[str, Any] | None = None


class VectorHealthResponse(BaseModel):
    healthy: bool
    model_verified: bool
    model_status: str
    visual_model_verified: bool = False
    visual_model_status: str = "NOT_CHECKED"
    collection_name: str
    qdrant_points_count: int
    visual_collection_name: str | None = None
    visual_qdrant_points_count: int = 0
    consistency: dict[str, Any]


class VectorReconcileRequest(BaseModel):
    dry_run: bool = True


class VectorReconcileResponse(BaseModel):
    healthy: bool
    dry_run: bool
    collection_name: str
    qdrant_points_scanned: int
    sqlite_published_refs: int
    orphan_qdrant_points_detected: int
    orphan_sqlite_refs_detected: int
    missing_in_qdrant_count: int
    pending_outbox_deletions: int
    processed_outbox_events: int
    deleted_qdrant_orphans: int
    deleted_sqlite_orphans: int
    repaired_index_states: int
    visual_consistency: dict[str, Any] | None = None
    lexical_consistency: dict[str, Any] | None = None
    graph_consistency: dict[str, Any] | None = None
    repair_plan: dict[str, Any] = Field(default_factory=dict)
    checked_at_utc: str
