"""Pydantic schemas for Phase 6 OCR diagnostics, visual assets, and multimodal search."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class OcrTriggerRequest(BaseModel):
    strategy: str = Field(default="auto", pattern="^(auto|document_scan|scene_text)$")
    page_numbers: list[int] | None = None
    priority: int = Field(default=5, ge=1, le=10)


class OcrResultResponse(BaseModel):
    id: UUID
    visual_asset_id: UUID | None = None
    source_id: UUID
    knowledge_base_id: UUID
    content_unit_id: UUID | None = None
    content_generation: int
    page_number: int | None = None
    ocr_engine: str
    ocr_version: str
    ocr_language: str
    extracted_text: str
    mean_confidence: float | None = None
    confidence_metadata: dict[str, Any] = Field(default_factory=dict)
    word_boxes: list[dict[str, Any]] = Field(default_factory=list)
    processing_configuration: dict[str, Any] = Field(default_factory=dict)
    processing_duration_ms: float
    status: str
    created_at: datetime


class VisualAssetOccurrenceResponse(BaseModel):
    id: UUID
    visual_asset_id: UUID
    page_number: int | None = None
    occurrence_index: int = 0
    bounding_box: list[float] | None = None
    coordinate_space: str = "PDF_POINTS"
    extraction_method: str
    nearby_text: str | None = None
    created_at: datetime


class VisualAssetResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    source_id: UUID
    content_generation: int
    asset_type: str
    media_type: str
    width: int
    height: int
    image_hash: str
    perceptual_hash: str | None = None
    page_number: int | None = None
    bounding_box: list[float] | None = None
    coordinate_space: str
    extraction_method: str
    processing_status: str
    derivative_storage_reference: str
    thumbnail_storage_reference: str | None = None
    derivative_sha256: str | None = None
    derivative_byte_size: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    ocr_result: OcrResultResponse | None = None
    occurrences: list[VisualAssetOccurrenceResponse] = Field(default_factory=list)
    created_at: datetime


class VisualIndexStatusResponse(BaseModel):
    source_id: UUID
    knowledge_base_id: UUID
    content_generation: int
    collection_name: str
    model_version: str
    visual_asset_count: int
    indexed_asset_count: int
    published_vector_count: int
    all_assets_indexed: bool


class VisualTextSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    asset_types: list[str] | None = None
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    require_kb_scope: bool = False


class VisualSearchHitResponse(BaseModel):
    rank: int
    score: float
    visual_asset_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    source_filename: str
    asset_type: str
    media_type: str
    width: int
    height: int
    image_hash: str
    derivative_storage_reference: str
    thumbnail_storage_reference: str | None = None
    content_generation: int
    visual_index_generation: int
    model_version: str
    model_revision: str = ""
    qdrant_point_id: str
    page_number: int | None = None
    bounding_box: list[float] | None = None
    coordinate_space: str = "IMAGE_PIXELS"
    ocr_text_preview: str | None = None
    ocr_mean_confidence: float | None = None
    nearby_text: str | None = None
    occurrence_pages: list[int] = Field(default_factory=list)
    occurrence_count: int = 1


class VisualSearchResponse(BaseModel):
    query: str | None = None
    query_modality: str
    query_image_format: str | None = None
    query_image_dimensions: list[int] | None = None
    knowledge_base_id: UUID | None = None
    top_k: int
    total_results: int
    total_candidates: int
    filtered_stale_or_orphaned: int
    partial_results: bool = False
    model_version: str
    collection_name: str
    elapsed_ms: float
    results: list[VisualSearchHitResponse]


class MultimodalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    text_top_k: int = Field(default=5, ge=0, le=30)
    visual_top_k: int = Field(default=3, ge=0, le=20)
    include_text: bool = True
    include_visual: bool = True
    require_kb_scope: bool = False
    file_types: list[str] | None = None
    asset_types: list[str] | None = None


class MultimodalSearchResponse(BaseModel):
    query: str
    knowledge_base_id: UUID | None = None
    score_comparability_note: str
    text_collection_name: str
    visual_collection_name: str
    text_results: list[dict[str, Any]]
    visual_results: list[VisualSearchHitResponse]
    total_text_results: int
    total_visual_results: int
    filtered_stale_or_orphaned: dict[str, int]
    timings_ms: dict[str, float]
    warnings: list[str] = Field(default_factory=list)
