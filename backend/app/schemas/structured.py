"""Pydantic schemas for Phase 7 structured tables, profiling, analytics queries, & table search."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from backend.app.structured.query_contracts import StructuredQueryPlan


class StructuredColumnResponse(BaseModel):
    id: UUID | None = None
    column_index: int
    raw_header: str
    canonical_name: str
    inferred_type: str
    nullable: bool = True
    distinct_count: int = 0
    null_count: int = 0
    min_value: str | None = None
    max_value: str | None = None
    mean_value: float | None = None
    sum_value: str | None = None
    sample_values: list[Any] = Field(default_factory=list)
    type_confidence: float = 1.0
    quality_notes: list[str] = Field(default_factory=list)


class StructuredTableResponse(BaseModel):
    id: UUID
    dataset_id: UUID
    knowledge_base_id: UUID
    source_id: UUID
    content_generation: int
    table_name: str
    canonical_name: str
    sheet_name: str | None = None
    table_index: int
    source_page_number: int | None = None
    row_count: int
    column_count: int
    header_confidence: float
    title_caption: str | None = None
    extraction_method: str
    processing_status: str
    structured_index_generation: int = 0
    columns: list[StructuredColumnResponse] = Field(default_factory=list)
    quality_warnings: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class StructuredRowResponse(BaseModel):
    row_index: int
    raw_cells: dict[str, str | None] = Field(default_factory=dict)
    typed_cells: dict[str, Any] = Field(default_factory=dict)


class StructuredTableProfileResponse(BaseModel):
    table_id: UUID
    table_name: str
    source_id: UUID
    knowledge_base_id: UUID
    profile_summary: dict[str, Any] = Field(default_factory=dict)
    quality_warnings: list[dict[str, Any]] = Field(default_factory=list)


class StructuredIndexRequest(BaseModel):
    force_reindex: bool = False


class StructuredIndexResponse(BaseModel):
    source_id: UUID
    content_generation: int
    collection_name: str
    tables_indexed: int
    table_ids: list[UUID] = Field(default_factory=list)
    skipped: bool = False


class StructuredTableQueryRequest(BaseModel):
    question: str | None = Field(default=None, min_length=1, max_length=2000)
    plan: StructuredQueryPlan | None = None


class AnalyticalQueryRunResponse(BaseModel):
    run_id: UUID
    table_id: UUID | None = None
    knowledge_base_id: UUID
    question: str
    planner_mode: str
    validation_status: str
    execution_status: str
    query_plan: dict[str, Any] | None = None
    result_rows: list[dict[str, Any]] = Field(default_factory=list)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    cell_citations: list[dict[str, Any]] = Field(default_factory=list)
    row_count_scanned: int
    execution_ms: float
    error_message: str | None = None
    plan_version: str | None = None
    plan_hash: str | None = None
    result_hash: str | None = None
    precision_policy: str | None = None
    completeness_status: str | None = None
    lineage: dict[str, Any] | None = None
    created_at: datetime


class TableSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    require_kb_scope: bool = False


class TableSearchHitResponse(BaseModel):
    rank: int
    score: float
    table_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    source_filename: str
    table_name: str
    canonical_name: str
    sheet_name: str | None = None
    source_page_number: int | None = None
    row_count: int
    column_count: int
    content_generation: int
    columns: list[dict[str, Any]] = Field(default_factory=list)
    extraction_method: str


class TableSearchResponse(BaseModel):
    query: str
    knowledge_base_id: UUID | None = None
    collection_name: str
    model_version: str
    total_results: int
    filtered_stale_or_orphaned: int
    elapsed_ms: float
    results: list[TableSearchHitResponse]
