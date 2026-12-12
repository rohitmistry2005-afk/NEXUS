"""Typed retrieval and provenance contracts for Phase 4.1 semantic search and Phase 5 RAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievedEvidence:
    """Authoritatively hydrated chunk evidence validated against SQLite metadata and generations."""

    rank: int
    score: float
    chunk_id: str
    source_id: str
    knowledge_base_id: str
    source_filename: str
    media_type: str
    file_extension: str
    text: str
    token_count: int
    sequence_index: int
    content_generation: int
    active_index_generation: int
    model_version: str
    model_revision: str
    chunk_content_hash: str
    normalized_start_offset: int
    normalized_end_offset: int
    qdrant_point_id: str
    contributing_content_unit_ids: list[str] = field(default_factory=list)
    page_number: int | None = None
    paragraph_index: int | None = None
    heading_path: list[str] = field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    bounding_box: dict[str, Any] | list[float] | None = None
    audio_asset_id: str | None = None
    audio_transcript_id: str | None = None
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None
    video_asset_id: str | None = None
    video_frame_id: str | None = None
    video_timestamp_ms: int | None = None
    extraction_completeness: str = "COMPLETE"
    ocr_required: bool = False
    processing_warnings: list[str] = field(default_factory=list)
    modality: str = "document"
    retrieval_mode: str = "dense"
    retrieval_channels: list[str] = field(default_factory=lambda: ["dense"])
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    graph_hops: int | None = None
    graph_path: list[str] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "knowledge_base_id": self.knowledge_base_id,
            "source_filename": self.source_filename,
            "media_type": self.media_type,
            "file_extension": self.file_extension,
            "text": self.text,
            "token_count": self.token_count,
            "sequence_index": self.sequence_index,
            "content_generation": self.content_generation,
            "active_index_generation": self.active_index_generation,
            "model_version": self.model_version,
            "model_revision": self.model_revision,
            "chunk_content_hash": self.chunk_content_hash,
            "contributing_content_unit_ids": list(self.contributing_content_unit_ids),
            "page_number": self.page_number,
            "paragraph_index": self.paragraph_index,
            "heading_path": list(self.heading_path),
            "line_start": self.line_start,
            "line_end": self.line_end,
            "bounding_box": self.bounding_box,
            "audio_asset_id": self.audio_asset_id,
            "audio_transcript_id": self.audio_transcript_id,
            "audio_start_ms": self.audio_start_ms,
            "audio_end_ms": self.audio_end_ms,
            "video_asset_id": self.video_asset_id,
            "video_frame_id": self.video_frame_id,
            "video_timestamp_ms": self.video_timestamp_ms,
            "normalized_start_offset": self.normalized_start_offset,
            "normalized_end_offset": self.normalized_end_offset,
            "extraction_completeness": self.extraction_completeness,
            "ocr_required": self.ocr_required,
            "processing_warnings": list(self.processing_warnings),
            "qdrant_point_id": self.qdrant_point_id,
            "modality": self.modality,
            "retrieval_mode": self.retrieval_mode,
            "retrieval_channels": list(self.retrieval_channels),
            "bm25_score": self.bm25_score,
            "dense_score": self.dense_score,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "graph_hops": self.graph_hops,
            "graph_path": list(self.graph_path),
            "matched_entities": list(self.matched_entities),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RetrievedVisualEvidence:
    """Authoritatively hydrated visual asset evidence from nexus_visual_v1 + SQLite."""

    rank: int
    score: float
    visual_asset_id: str
    source_id: str
    knowledge_base_id: str
    source_filename: str
    asset_type: str
    media_type: str
    width: int
    height: int
    image_hash: str
    derivative_storage_reference: str
    thumbnail_storage_reference: str | None
    content_generation: int
    visual_index_generation: int
    model_version: str
    model_revision: str
    qdrant_point_id: str
    page_number: int | None = None
    bounding_box: list[float] | None = None
    coordinate_space: str = "IMAGE_PIXELS"
    ocr_text_preview: str | None = None
    ocr_mean_confidence: float | None = None
    nearby_text: str | None = None
    occurrence_pages: list[int] = field(default_factory=list)
    occurrence_count: int = 1
    derivative_sha256: str | None = None
    derivative_byte_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "visual_asset_id": self.visual_asset_id,
            "source_id": self.source_id,
            "knowledge_base_id": self.knowledge_base_id,
            "source_filename": self.source_filename,
            "asset_type": self.asset_type,
            "media_type": self.media_type,
            "width": self.width,
            "height": self.height,
            "image_hash": self.image_hash,
            "derivative_storage_reference": self.derivative_storage_reference,
            "thumbnail_storage_reference": self.thumbnail_storage_reference,
            "derivative_sha256": self.derivative_sha256,
            "derivative_byte_size": self.derivative_byte_size,
            "content_generation": self.content_generation,
            "visual_index_generation": self.visual_index_generation,
            "model_version": self.model_version,
            "model_revision": self.model_revision,
            "qdrant_point_id": self.qdrant_point_id,
            "page_number": self.page_number,
            "bounding_box": self.bounding_box,
            "coordinate_space": self.coordinate_space,
            "ocr_text_preview": self.ocr_text_preview,
            "ocr_mean_confidence": self.ocr_mean_confidence,
            "nearby_text": self.nearby_text,
            "occurrence_pages": list(self.occurrence_pages),
            "occurrence_count": self.occurrence_count,
        }
