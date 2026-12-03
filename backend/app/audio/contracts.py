"""Typed contracts & constants for Phase 8 audio ingestion, decoding, & transcription."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

SUPPORTED_AUDIO_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".wav": ("wav", "audio/wav"),
    ".mp3": ("mp3", "audio/mpeg"),
    ".flac": ("flac", "audio/flac"),
    ".m4a": ("m4a", "audio/mp4"),
    ".ogg": ("ogg", "audio/ogg"),
}

SUPPORTED_AUDIO_CODECS = frozenset(
    {
        "pcm_s16le",
        "pcm_s16be",
        "pcm_s24le",
        "pcm_s32le",
        "pcm_u8",
        "pcm_f32le",
        "pcm_f64le",
        "mp3",
        "mp3float",
        "flac",
        "aac",
        "opus",
        "vorbis",
    }
)


class AudioLifecycleStatus(StrEnum):
    UPLOADED = "UPLOADED"
    VALIDATING = "VALIDATING"
    TRANSCRIPTION_PENDING = "TRANSCRIPTION_PENDING"
    TRANSCRIBING = "TRANSCRIBING"
    TRANSCRIBED = "TRANSCRIBED"
    PARTIALLY_TRANSCRIBED = "PARTIALLY_TRANSCRIBED"
    NO_SPEECH_DETECTED = "NO_SPEECH_DETECTED"
    EMBEDDING_PENDING = "EMBEDDING_PENDING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    STALE = "STALE"
    DELETING = "DELETING"


@dataclass(frozen=True)
class AudioMetadata:
    """Authoritative audio container & stream properties validated prior to decoding."""

    container_format: str
    codec: str
    duration_ms: int
    duration_source: str
    sample_rate: int
    channels: int
    bitrate: int | None
    stream_index: int
    file_size_bytes: int
    media_type: str
    decoder_backend: str = "pyav"
    warnings: list[str] = field(default_factory=list)
    timeline_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodedAudioWindow:
    """Single bounded mono float32 16 kHz audio window streamed from decoder."""

    window_index: int
    start_ms: int
    end_ms: int
    sample_rate: int
    samples: np.ndarray
    rms_amplitude: float
    peak_amplitude: float
    overlap_prefix_ms: int = 0
    timing_provenance: str = "pts_derived"
    corrupt_packets_in_window: int = 0
    estimated_lost_ms: int = 0
    gaps: list[dict[str, Any]] = field(default_factory=list)
    discontinuities: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class TranscriptSegmentDraft:
    """Timestamp-bounded transcript segment produced by Whisper & normalized cleanly."""

    segment_index: int
    start_ms: int
    end_ms: int
    original_text: str
    normalized_text: str
    language: str | None
    timing_metadata: dict[str, Any] = field(default_factory=dict)
    confidence_metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TranscriptionOutput:
    """Complete Whisper transcription outcome including provenance & completeness state."""

    model_id: str
    model_revision: str
    requested_language: str | None
    detected_language: str | None
    language_detection_method: str
    transcription_config: dict[str, Any]
    transcription_config_hash: str
    segments: list[TranscriptSegmentDraft]
    processed_duration_ms: int
    processing_completeness: str
    processing_duration_ms: float
    transcript_hash: str
    status: str
    warnings: list[str] = field(default_factory=list)
    declared_duration_ms: int = 0
    decoded_duration_ms: int = 0
    decoded_sample_count: int = 0
    expected_window_count: int = 0
    completed_window_count: int = 0
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    silence_window_count: int = 0
    timing_provenance: str = "pts_derived"
    missing_ranges: list[dict[str, Any]] = field(default_factory=list)
    timeline_discontinuities: list[dict[str, Any]] = field(default_factory=list)


def format_timestamp_ms(ms: int) -> str:
    """Format millisecond offset as MM:SS or HH:MM:SS cleanly."""
    clamped = max(0, int(ms))
    total_seconds = clamped // 1000
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_timestamp_range(start_ms: int, end_ms: int) -> str:
    """Format closed millisecond interval [start_ms, end_ms] as human-readable span."""
    return f"{format_timestamp_ms(start_ms)}\u2013{format_timestamp_ms(max(start_ms, end_ms))}"
