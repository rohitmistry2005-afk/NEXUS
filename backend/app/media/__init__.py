"""Shared canonical media timeline abstractions reusable across audio & video processing."""

from backend.app.media.contracts import (
    MediaGapRecord,
    StreamTimelineInfo,
    TimelineDiscontinuity,
    TimestampProvenance,
)
from backend.app.media.timeline import CanonicalMediaTimeline, exact_pts_to_ms, normalize_fraction

__all__ = [
    "CanonicalMediaTimeline",
    "MediaGapRecord",
    "StreamTimelineInfo",
    "TimelineDiscontinuity",
    "TimestampProvenance",
    "exact_pts_to_ms",
    "normalize_fraction",
]
