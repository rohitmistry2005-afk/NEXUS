"""Pydantic request/response schemas for Phase 9 video assets, frames, & search endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class VideoAssetResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    source_id: UUID
    content_generation: int
    media_type: str
    container_format: str
    codec: str
    duration_ms: int
    width: int
    height: int
    fps: float
    rotation_degrees: int = 0
    has_audio: bool
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    stream_start_ms: int = 0
    container_origin_ms: int = 0
    timing_provenance: str = "pts_derived"
    processing_status: str
    processing_completeness: str = "COMPLETE"
    decoded_frame_count: int = 0
    retained_frame_count: int = 0
    unique_frame_count: int = 0
    ocr_evaluated_count: int = 0
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    frame_sampling_policy: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class VideoFrameResponse(BaseModel):
    id: UUID
    video_asset_id: UUID
    frame_index: int
    timestamp_ms: int
    display_timestamp: str
    duration_hint_ms: int | None = None
    timing_provenance: str = "pts_derived"
    extraction_reason: str
    scene_score: float = 0.0
    visual_asset_id: UUID | None = None
    is_duplicate: bool = False
    duplicate_of_frame_index: int | None = None
    width: int
    height: int
    derivative_storage_reference: str
    thumbnail_storage_reference: str
    ocr_text_preview: str | None = None
    ocr_word_count: int = 0
    ocr_status: str = "NOT_RUN"
    processing_status: str


class VideoStatusResponse(BaseModel):
    video_asset_id: UUID
    source_id: UUID
    content_generation: int
    processing_status: str
    processing_completeness: str
    duration_ms: int
    retained_frame_count: int
    unique_frame_count: int
    ocr_evaluated_count: int
    audio_status: str | None = None
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    warnings: list[str] = Field(default_factory=list)


class VideoSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    video_asset_id: UUID | None = None
    modalities: list[str] | None = None
    language: str | None = Field(default=None, max_length=16)
    start_ms_gte: int | None = Field(default=None, ge=0)
    end_ms_lte: int | None = Field(default=None, ge=1)
    temporal_filter_mode: Literal["overlap", "contained"] = "overlap"
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    require_kb_scope: bool = False


class VideoSearchResponse(BaseModel):
    query: str | None = None
    query_mode: str | None = None
    knowledge_base_id: str | None = None
    top_k: int
    total_results: int
    transcript_results: list[dict[str, Any]] = Field(default_factory=list)
    ocr_results: list[dict[str, Any]] = Field(default_factory=list)
    frame_results: list[dict[str, Any]] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list)
    scanned_candidates: int = 0
    filtered_stale_or_orphaned: int = 0
    search_latency_ms: float = 0.0
