"""Contracts for shared canonical media timelines across Phase 8.1 Audio and Phase 9 Video."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction
from typing import Any


class TimestampProvenance(StrEnum):
    PTS_DERIVED = "pts_derived"
    SAMPLE_ESTIMATED = "sample_estimated"
    CONTAINER_ESTIMATED = "container_estimated"
    FALLBACK_RECONSTRUCTED = "fallback_reconstructed"


@dataclass(frozen=True)
class StreamTimelineInfo:
    """Authoritative time-base and offset metadata for one media stream."""

    stream_index: int
    stream_kind: str  # "audio" | "video"
    time_base: Fraction
    start_pts: int | None
    start_time_ms: int
    duration_pts: int | None
    duration_ms: int | None
    timing_provenance: TimestampProvenance

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_index": self.stream_index,
            "stream_kind": self.stream_kind,
            "time_base": f"{self.time_base.numerator}/{self.time_base.denominator}",
            "start_pts": self.start_pts,
            "start_time_ms": self.start_time_ms,
            "duration_pts": self.duration_pts,
            "duration_ms": self.duration_ms,
            "timing_provenance": self.timing_provenance.value,
        }


@dataclass(frozen=True)
class TimelineDiscontinuity:
    """Recorded gap, backward jump, or non-monotonic PTS event on a stream."""

    stream_index: int
    stream_kind: str
    expected_ms: int
    actual_ms: int
    delta_ms: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_index": self.stream_index,
            "stream_kind": self.stream_kind,
            "expected_ms": self.expected_ms,
            "actual_ms": self.actual_ms,
            "delta_ms": self.delta_ms,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MediaGapRecord:
    """Dropped packet / unreadable media interval recorded during decoding."""

    stream_index: int
    start_ms: int | None
    end_ms: int | None
    estimated_lost_ms: int
    reason: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_index": self.stream_index,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "estimated_lost_ms": self.estimated_lost_ms,
            "reason": self.reason,
            "warnings": list(self.warnings),
        }
