"""Typed contracts and safety constants for Phase 9 Video Intelligence Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from backend.app.audio.contracts import AudioMetadata, TranscriptionOutput

SUPPORTED_VIDEO_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".mp4": ("mp4", "video/mp4"),
    ".mov": ("mov", "video/quicktime"),
    ".mkv": ("matroska", "video/x-matroska"),
    ".webm": ("webm", "video/webm"),
}

SUPPORTED_VIDEO_CODECS = frozenset(
    {
        "h264",
        "hevc",
        "vp8",
        "vp9",
        "mpeg4",
        "mjpeg",
        "av1",
    }
)


class VideoLifecycleStatus(StrEnum):
    UPLOADED = "UPLOADED"
    VALIDATING = "VALIDATING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    PARTIALLY_READY = "PARTIALLY_READY"
    EMBEDDING_PENDING = "EMBEDDING_PENDING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    STALE = "STALE"
    DELETING = "DELETING"


@dataclass(frozen=True)
class VideoMetadata:
    """Authoritative container & stream properties validated prior to frame decoding."""

    container_format: str
    codec: str
    duration_ms: int
    duration_source: str
    width: int
    height: int
    fps: float
    rotation_degrees: int
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    video_stream_index: int
    audio_stream_index: int | None
    file_size_bytes: int
    media_type: str
    decoder_backend: str = "pyav"
    warnings: list[str] = field(default_factory=list)
    timeline_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SampledVideoFrameDraft:
    """Processed sampled video frame derivative, perceptual hash, & timeline provenance."""

    frame_index: int
    timestamp_ms: int
    duration_hint_ms: int | None
    timing_provenance: str
    extraction_reason: str
    scene_score: float
    width: int
    height: int
    image_hash: str
    perceptual_hash: str
    derivative_storage_reference: str
    derivative_sha256: str
    derivative_byte_size: int
    thumbnail_storage_reference: str
    thumbnail_sha256: str
    thumbnail_byte_size: int
    media_type: str = "image/png"
    is_duplicate_of_frame_index: int | None = None
    duplicate_similarity_hamming: int | None = None
    visual_asset_id: str | None = None
    reused_visual_asset: bool = False


@dataclass(frozen=True)
class VideoFrameOcrDraft:
    """Bounded Tesseract OCR extraction bound to a sampled video frame & timestamp."""

    frame_index: int
    timestamp_ms: int
    text: str
    raw_text: str
    word_count: int
    line_count: int
    mean_confidence: float | None
    bounding_boxes: list[dict[str, Any]]
    is_empty: bool
    warnings: list[str] = field(default_factory=list)
    reused_from_frame_index: int | None = None


@dataclass
class VideoProcessingResult:
    """Complete deterministic Phase 9 outcome before SQLite & Qdrant persistence."""

    metadata: VideoMetadata
    frames: list[SampledVideoFrameDraft]
    ocr_results: list[VideoFrameOcrDraft]
    audio_metadata: AudioMetadata | None
    transcription_output: TranscriptionOutput | None
    audio_status: str  # COMPLETED | PARTIAL | NO_SPEECH_DETECTED | NO_AUDIO | FAILED
    processing_completeness: str  # COMPLETE | PARTIAL
    decoded_frame_count: int
    retained_frame_count: int
    unique_frame_count: int
    ocr_evaluated_count: int
    ocr_reused_count: int
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    missing_ranges: list[dict[str, Any]] = field(default_factory=list)
    timeline_discontinuities: list[dict[str, Any]] = field(default_factory=list)
    frame_sampling_policy: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    processing_duration_ms: float = 0.0
