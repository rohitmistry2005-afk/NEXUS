"""Strict pre-decode security & container/codec validation for Phase 9 video ingestion."""

from __future__ import annotations

import contextlib
from fractions import Fraction
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    VideoProcessingDisabledError,
    VideoValidationError,
)
from backend.app.media.timeline import CanonicalMediaTimeline
from backend.app.video.contracts import (
    SUPPORTED_VIDEO_CODECS,
    SUPPORTED_VIDEO_EXTENSIONS,
    VideoMetadata,
)

_DISALLOWED_TEXT_SIGNATURES = (
    b"#EXTM3U",
    b"<!DOCTYPE",
    b"<html",
    b"<HTML",
    b"<script",
    b"MZ",
    b"\x7fELF",
    b"%PDF-",
    b"PK\x03\x04",
)


def _extract_rotation_degrees(stream: Any) -> int:
    """Read display matrix / metadata rotation degrees normalized to 0, 90, 180, 270."""
    raw_deg = 0
    try:
        meta = getattr(stream, "metadata", None) or {}
        if "rotate" in meta:
            raw_deg = int(float(str(meta["rotate"])))
    except Exception:
        raw_deg = 0

    if raw_deg == 0:
        for sd in getattr(stream, "side_data", []) or []:
            sd_type = str(getattr(sd, "type", "")).lower()
            if "display" in sd_type or "matrix" in sd_type or "rotat" in sd_type:
                angle = getattr(sd, "rotation", None)
                if angle is None and isinstance(sd, dict):
                    angle = sd.get("rotation")
                if angle is not None:
                    with contextlib.suppress(Exception):
                        raw_deg = int(round(float(angle)))
                        break
    norm = raw_deg % 360
    if norm not in (0, 90, 180, 270):
        # Round to closest right angle cleanly
        norm = int(round(norm / 90.0) * 90) % 360
    return norm


def _extract_fps(stream: Any) -> float:
    for attr in ("average_rate", "guessed_rate", "base_rate"):
        rate = getattr(stream, attr, None)
        if rate is not None:
            try:
                val = float(Fraction(rate))
                if val > 0.0:
                    return val
            except Exception:
                continue
    return 0.0


class VideoValidator:
    """Validates video container, resolution, fps, duration, rotation, and optional audio."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate_video_file(
        self,
        file_path: Path,
        *,
        original_filename: str | None = None,
    ) -> VideoMetadata:
        if not self._settings.video_enabled:
            raise VideoProcessingDisabledError(
                "Video processing is disabled by NEXUS_VIDEO_ENABLED=false."
            )
        if not file_path.exists() or not file_path.is_file():
            raise VideoValidationError(f"Video file '{file_path.name}' does not exist.")

        name = original_filename or file_path.name
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise VideoValidationError(
                f"Unsupported video file extension '{ext}'.",
                details={"extension": ext, "supported": sorted(SUPPORTED_VIDEO_EXTENSIONS.keys())},
            )

        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise VideoValidationError(f"Video file '{name}' is empty.")

        max_bytes = int(self._settings.max_video_upload_mb * 1024 * 1024)
        if size_bytes > max_bytes:
            raise VideoValidationError(
                f"Video file '{name}' ({size_bytes} bytes) exceeds "
                f"{self._settings.max_video_upload_mb} MB upload limit.",
                details={"file_size_bytes": size_bytes, "max_bytes": max_bytes},
            )

        with file_path.open("rb") as fh:
            head = fh.read(512)
        for bad_sig in _DISALLOWED_TEXT_SIGNATURES:
            if head.startswith(bad_sig) or (bad_sig == b"<html" and bad_sig in head[:128].lower()):
                raise VideoValidationError(
                    f"File '{name}' contains a disallowed non-video header signature.",
                    details={"filename": name},
                )

        # Basic container magic checks for Matroska/WebM (EBML) and MP4/MOV ('ftyp'/'moov'/'wide')
        if ext in (".mkv", ".webm") and not head.startswith(b"\x1a\x45\xdf\xa3"):
            raise VideoValidationError(
                f"File '{name}' does not start with a valid Matroska/WebM EBML header.",
                details={"filename": name},
            )
        if (
            ext in (".mp4", ".mov")
            and (len(head) < 12 or b"ftyp" not in head[:32])
            and (
                len(head) < 8
                or head[4:8] not in (b"ftyp", b"moov", b"wide", b"free", b"mdat")
            )
        ):
            raise VideoValidationError(
                f"File '{name}' does not contain a valid MP4/MOV ISO-BMFF container header.",
                details={"filename": name},
            )

        expected_container, canonical_mime = SUPPORTED_VIDEO_EXTENSIONS[ext]
        import av

        warnings: list[str] = []
        container = None
        try:
            container = av.open(str(file_path), mode="r")
            fmt_name = (getattr(container.format, "name", "") or "").lower()
            allowed_fmt_tokens = {
                ".mp4": ("mp4", "mov", "3gp", "m4v"),
                ".mov": ("mov", "mp4"),
                ".mkv": ("matroska", "webm"),
                ".webm": ("webm", "matroska"),
            }[ext]
            if not any(tok in fmt_name for tok in allowed_fmt_tokens):
                raise VideoValidationError(
                    f"Container format '{fmt_name}' does not match extension '{ext}'.",
                    details={"detected_format": fmt_name, "extension": ext},
                )

            video_streams = list(container.streams.video)
            if not video_streams:
                raise VideoValidationError(
                    f"Video file '{name}' contains no video stream.",
                    details={"filename": name},
                )
            vstream = video_streams[0]
            if len(video_streams) > 1:
                warnings.append(
                    f"Container has {len(video_streams)} video streams; using primary stream "
                    f"index {vstream.index}."
                )

            vcodec = (getattr(vstream.codec_context, "name", None) or "").lower()
            if vcodec not in SUPPORTED_VIDEO_CODECS:
                raise VideoValidationError(
                    f"Video codec '{vcodec or 'unknown'}' is not in supported Phase 9 allowlist.",
                    details={"codec": vcodec, "supported": sorted(SUPPORTED_VIDEO_CODECS)},
                )

            width = int(getattr(vstream.codec_context, "width", 0) or 0)
            height = int(getattr(vstream.codec_context, "height", 0) or 0)
            rotation = _extract_rotation_degrees(vstream)
            if width < 16 or height < 16:
                raise VideoValidationError(
                    f"Video resolution {width}x{height} is below minimum valid bounds.",
                    details={"width": width, "height": height},
                )
            max_pixels = int(self._settings.max_video_width) * int(self._settings.max_video_height)
            if (
                width > self._settings.max_video_width
                and width > self._settings.max_video_height
            ) or (width * height > max_pixels * 1.1):
                # Allow 1080x1920 vertical 1080p phone recordings cleanly within same pixel cap
                raise VideoValidationError(
                    f"Video resolution {width}x{height} exceeds configured Phase 9 ceiling "
                    f"({self._settings.max_video_width}x{self._settings.max_video_height}).",
                    details={"width": width, "height": height},
                )
            if (width * height) > int(self._settings.max_decoded_pixels):
                raise VideoValidationError(
                    f"Video pixel area ({width * height}) exceeds max_decoded_pixels.",
                    details={"pixels": width * height},
                )

            fps = _extract_fps(vstream)
            if fps > self._settings.max_video_fps * 1.05:
                raise VideoValidationError(
                    f"Video frame rate ({fps:.2f} fps) exceeds configured limit "
                    f"({self._settings.max_video_fps} fps).",
                    details={"fps": fps, "max_fps": self._settings.max_video_fps},
                )
            if fps <= 0.0:
                warnings.append("Video stream FPS metadata absent; timestamps rely on frame PTS.")

            timeline = CanonicalMediaTimeline.from_av_container(
                container, av_time_base=av.time_base
            )
            v_tl = timeline.streams.get(int(vstream.index))
            duration_ms = 0
            duration_source = "unknown"
            if v_tl is not None and v_tl.duration_ms and v_tl.duration_ms > 0:
                duration_ms = v_tl.duration_ms
                duration_source = "stream_header"
            elif timeline.container_duration_ms and timeline.container_duration_ms > 0:
                duration_ms = timeline.container_duration_ms
                duration_source = "container_header"
            else:
                warnings.append(
                    "Video container duration missing; runtime frame decoding will enforce bounds."
                )

            max_dur_ms = int(self._settings.max_video_duration_seconds * 1000)
            if duration_ms > max_dur_ms:
                raise VideoValidationError(
                    f"Declared video duration ({duration_ms / 1000.0:.1f}s) exceeds "
                    f"{self._settings.max_video_duration_seconds}s ceiling.",
                    details={"duration_ms": duration_ms, "max_duration_ms": max_dur_ms},
                )

            # Inspect optional audio stream safely without failing silent videos
            audio_streams = list(container.streams.audio)
            has_audio = False
            audio_codec: str | None = None
            audio_sr: int | None = None
            audio_ch: int | None = None
            audio_idx: int | None = None
            if audio_streams:
                astream = audio_streams[0]
                cand_codec = (getattr(astream.codec_context, "name", None) or "").lower()
                cand_sr = int(getattr(astream.codec_context, "sample_rate", 0) or 0)
                cand_ch = int(getattr(astream.codec_context, "channels", 0) or 0)
                if cand_sr <= 0 or cand_ch <= 0 or cand_ch > self._settings.max_audio_channels:
                    warnings.append(
                        f"Audio stream {astream.index} has unusual parameters "
                        f"(sr={cand_sr}, ch={cand_ch}); speech track disabled cleanly."
                    )
                else:
                    has_audio = True
                    audio_codec = cand_codec
                    audio_sr = cand_sr
                    audio_ch = cand_ch
                    audio_idx = int(astream.index)

            return VideoMetadata(
                container_format=expected_container,
                codec=vcodec,
                duration_ms=max(0, duration_ms),
                duration_source=duration_source,
                width=width,
                height=height,
                fps=round(fps, 3),
                rotation_degrees=rotation,
                has_audio=has_audio,
                audio_codec=audio_codec,
                audio_sample_rate=audio_sr,
                audio_channels=audio_ch,
                video_stream_index=int(vstream.index),
                audio_stream_index=audio_idx,
                file_size_bytes=size_bytes,
                media_type=canonical_mime,
                decoder_backend="pyav",
                warnings=warnings,
                timeline_metadata=timeline.to_dict(),
            )
        except VideoValidationError:
            raise
        except Exception as exc:
            raise VideoValidationError(
                f"Failed to validate video container '{name}': {exc}",
                details={"filename": name},
            ) from exc
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
