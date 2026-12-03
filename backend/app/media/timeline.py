"""Canonical rational time-base media timeline synchronization for audio & video streams."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from backend.app.media.contracts import (
    MediaGapRecord,
    StreamTimelineInfo,
    TimelineDiscontinuity,
    TimestampProvenance,
)

# Standard FFmpeg AV_TIME_BASE = 1_000_000 microseconds/second
_AV_TIME_BASE = Fraction(1, 1_000_000)


def normalize_fraction(value: Any, *, default: Fraction = Fraction(1, 1000)) -> Fraction:
    """Convert a PyAV time_base / Rational / tuple / float safely to exact Fraction."""
    if value is None:
        return default
    if isinstance(value, Fraction):
        return value if value > 0 else default
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        den = int(value.denominator)
        num = int(value.numerator)
        if den > 0 and num > 0:
            return Fraction(num, den)
        return default
    try:
        frac = Fraction(value)
        return frac if frac > 0 else default
    except Exception:
        return default


def exact_pts_to_ms(pts: int, time_base: Fraction) -> int:
    """Convert PTS * time_base to exact rounded integer milliseconds via round-to-nearest-even."""
    ms_frac = Fraction(int(pts)) * time_base * 1000
    return int(round(ms_frac))


@dataclass
class CanonicalMediaTimeline:
    """Maps heterogeneous container/stream PTS values onto a unified playback-relative ms axis."""

    container_start_time_raw: int | None = None
    container_origin_ms: int = 0
    container_duration_ms: int | None = None
    streams: dict[int, StreamTimelineInfo] = field(default_factory=dict)
    discontinuities: list[TimelineDiscontinuity] = field(default_factory=list)
    gaps: list[MediaGapRecord] = field(default_factory=list)
    max_discontinuity_records: int = 200

    @classmethod
    def from_av_container(
        cls, container: Any, *, av_time_base: int = 1_000_000
    ) -> CanonicalMediaTimeline:
        """Build authoritative timeline origin from PyAV container & its audio/video streams."""
        raw_c_start = getattr(container, "start_time", None)
        c_tb = Fraction(1, av_time_base)
        c_origin_ms = (
            exact_pts_to_ms(int(raw_c_start), c_tb)
            if raw_c_start is not None and int(raw_c_start) != 0
            else 0
        )
        # If container start_time is missing/N/A (large negative AV_NOPTS_VALUE), clamp cleanly
        if raw_c_start is not None and abs(int(raw_c_start)) > 10**14:
            raw_c_start = None
            c_origin_ms = 0

        raw_c_dur = getattr(container, "duration", None)
        c_dur_ms = (
            exact_pts_to_ms(int(raw_c_dur), c_tb)
            if raw_c_dur is not None and 0 < int(raw_c_dur) < 10**14
            else None
        )

        tl = cls(
            container_start_time_raw=int(raw_c_start) if raw_c_start is not None else None,
            container_origin_ms=c_origin_ms,
            container_duration_ms=c_dur_ms,
        )

        stream_candidates: list[tuple[str, Any]] = []
        for s in getattr(container.streams, "video", []):
            stream_candidates.append(("video", s))
        for s in getattr(container.streams, "audio", []):
            stream_candidates.append(("audio", s))

        # Determine true shared container origin when container.start_time wasn't populated
        stream_abs_starts: list[int] = []
        for _kind, st in stream_candidates:
            tb = normalize_fraction(getattr(st, "time_base", None))
            s_pts = getattr(st, "start_time", None)
            if s_pts is not None and abs(int(s_pts)) < 10**14:
                stream_abs_starts.append(exact_pts_to_ms(int(s_pts), tb))

        if tl.container_start_time_raw is None and stream_abs_starts:
            min_stream_start = min(stream_abs_starts)
            # Anchor container origin only when multiple streams share a non-zero offset
            # e.g., MPEG-TS 100s baseline; a lone 1.5s audio delay keeps origin=0
            if len(stream_abs_starts) >= 2 and min_stream_start != 0:
                tl.container_origin_ms = min_stream_start
            else:
                tl.container_origin_ms = 0

        for kind, st in stream_candidates:
            tb = normalize_fraction(getattr(st, "time_base", None))
            raw_s_start = getattr(st, "start_time", None)
            valid_start = raw_s_start is not None and abs(int(raw_s_start)) < 10**14
            if valid_start:
                abs_start_ms = exact_pts_to_ms(int(raw_s_start), tb)
                rel_start_ms = abs_start_ms - tl.container_origin_ms
                prov = TimestampProvenance.PTS_DERIVED
            else:
                rel_start_ms = 0
                prov = TimestampProvenance.SAMPLE_ESTIMATED

            raw_s_dur = getattr(st, "duration", None)
            dur_ms = (
                exact_pts_to_ms(int(raw_s_dur), tb)
                if raw_s_dur is not None and 0 < int(raw_s_dur) < 10**14
                else c_dur_ms
            )
            tl.streams[int(st.index)] = StreamTimelineInfo(
                stream_index=int(st.index),
                stream_kind=kind,
                time_base=tb,
                start_pts=int(raw_s_start) if valid_start else None,
                start_time_ms=rel_start_ms,
                duration_pts=int(raw_s_dur) if raw_s_dur is not None and valid_start else None,
                duration_ms=dur_ms,
                timing_provenance=prov,
            )
        return tl

    def pts_to_source_ms(
        self,
        stream_index: int,
        pts: int | None,
        *,
        fallback_sample_ms: int | None = None,
    ) -> tuple[int, TimestampProvenance]:
        """Convert stream PTS to playback-relative ms preserving stream offsets."""
        info = self.streams.get(stream_index)
        if pts is not None and info is not None and abs(int(pts)) < 10**14:
            abs_ms = exact_pts_to_ms(int(pts), info.time_base)
            return max(0, abs_ms - self.container_origin_ms), TimestampProvenance.PTS_DERIVED
        offset = info.start_time_ms if info is not None else 0
        if fallback_sample_ms is not None:
            return max(0, offset + int(fallback_sample_ms)), TimestampProvenance.SAMPLE_ESTIMATED
        return max(0, offset), TimestampProvenance.FALLBACK_RECONSTRUCTED

    def record_discontinuity(
        self,
        *,
        stream_index: int,
        stream_kind: str,
        expected_ms: int,
        actual_ms: int,
        reason: str,
    ) -> None:
        if len(self.discontinuities) >= self.max_discontinuity_records:
            return
        self.discontinuities.append(
            TimelineDiscontinuity(
                stream_index=stream_index,
                stream_kind=stream_kind,
                expected_ms=expected_ms,
                actual_ms=actual_ms,
                delta_ms=actual_ms - expected_ms,
                reason=reason,
            )
        )

    def record_gap(
        self,
        *,
        stream_index: int,
        start_ms: int | None,
        end_ms: int | None,
        estimated_lost_ms: int,
        reason: str,
        warnings: list[str] | None = None,
    ) -> None:
        self.gaps.append(
            MediaGapRecord(
                stream_index=stream_index,
                start_ms=start_ms,
                end_ms=end_ms,
                estimated_lost_ms=max(0, int(estimated_lost_ms)),
                reason=reason,
                warnings=list(warnings or []),
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "container_start_time_raw": self.container_start_time_raw,
            "container_origin_ms": self.container_origin_ms,
            "container_duration_ms": self.container_duration_ms,
            "streams": {str(k): v.to_dict() for k, v in self.streams.items()},
            "discontinuity_count": len(self.discontinuities),
            "discontinuities": [d.to_dict() for d in self.discontinuities[:25]],
            "gap_count": len(self.gaps),
            "gaps": [g.to_dict() for g in self.gaps[:25]],
        }
