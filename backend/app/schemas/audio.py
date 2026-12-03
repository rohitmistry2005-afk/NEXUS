"""Pydantic schemas for Phase 8 Audio Asset, Transcript, Segment, Search, & Diagnostics APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class AudioTranscribeRequest(BaseModel):
    language: str | None = Field(default=None, max_length=16)
    priority: int = Field(default=5, ge=1, le=10)


class AudioSegmentResponse(BaseModel):
    id: UUID
    audio_asset_id: UUID
    transcript_id: UUID
    segment_index: int
    start_ms: int
    end_ms: int
    display_range: str
    original_text: str
    normalized_text: str
    language: str | None = None
    timing_metadata: dict[str, Any] = Field(default_factory=dict)
    confidence_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime


class AudioAssetResponse(BaseModel):
    id: UUID
    knowledge_base_id: UUID
    source_id: UUID
    content_generation: int
    media_type: str
    container_format: str
    codec: str
    duration_ms: int
    sample_rate: int
    channels: int
    bitrate: int | None = None
    file_size_bytes: int
    decoder_backend: str
    stream_start_ms: int = 0
    container_origin_ms: int = 0
    timing_provenance: str = "pts_derived"
    processing_status: str
    language: str | None = None
    transcript_id: UUID | None = None
    segment_count: int = 0
    processing_completeness: str | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class AudioStatusResponse(AudioAssetResponse):
    chunk_count: int = 0
    index_status: str | None = None
    active_indexed_generation: int = 0


class AudioTranscriptResponse(BaseModel):
    id: UUID
    audio_asset_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    content_generation: int
    model_id: str
    model_revision: str
    detected_language: str | None = None
    language_probability: float | None = None
    full_text: str
    segment_count: int
    total_duration_ms: int
    processed_duration_ms: int
    declared_duration_ms: int = 0
    decoded_duration_ms: int = 0
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    silence_window_count: int = 0
    coverage_metadata: dict[str, Any] | None = None
    processing_completeness: str
    status: str
    warnings: list[str] = Field(default_factory=list)
    segments: list[AudioSegmentResponse] = Field(default_factory=list)
    total_segments: int
    offset: int
    limit: int
    created_at: datetime
    updated_at: datetime


class AudioSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    knowledge_base_id: UUID | None = None
    source_ids: list[UUID] | None = None
    audio_asset_id: UUID | None = None
    language: str | None = Field(default=None, max_length=16)
    start_ms_gte: int | None = Field(default=None, ge=0)
    end_ms_lte: int | None = Field(default=None, ge=1)
    temporal_filter_mode: Literal["overlap", "contained"] = "overlap"
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    require_kb_scope: bool = False


class AudioSearchHitResponse(BaseModel):
    rank: int
    score: float
    modality: str = "audio_transcript"
    chunk_id: UUID
    source_id: UUID
    knowledge_base_id: UUID
    audio_asset_id: UUID
    audio_transcript_id: UUID
    audio_segment_ids: list[str] = Field(default_factory=list)
    source_filename: str
    content_generation: int
    active_index_generation: int = 0
    chunk_content_hash: str = ""
    start_ms: int
    end_ms: int
    display_range: str
    duration_ms: int
    language: str | None = None
    model_id: str
    model_revision: str
    processing_completeness: str
    timing_provenance: str
    text: str
    qdrant_point_id: str


class AudioSearchResponse(BaseModel):
    query: str
    knowledge_base_id: str | None = None
    collection_name: str
    model_version: str
    top_k: int
    total_results: int
    total_candidates_scanned: int
    filtered_stale_or_orphaned: int
    partial_results: bool = False
    elapsed_ms: float
    results: list[AudioSearchHitResponse] = Field(default_factory=list)
