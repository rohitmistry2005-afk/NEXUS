"""Audio file container, stream, codec, duration, & security validator."""

from __future__ import annotations

import wave
from pathlib import Path

from backend.app.audio.contracts import (
    SUPPORTED_AUDIO_CODECS,
    SUPPORTED_AUDIO_EXTENSIONS,
    AudioMetadata,
)
from backend.app.core.config import Settings
from backend.app.core.exceptions import AudioValidationError
from backend.app.media.timeline import CanonicalMediaTimeline

_DISALLOWED_MAGIC_PREFIXES = (
    b"MZ",  # Windows PE executable
    b"\x7fELF",  # ELF executable
    b"#EXTM3U",  # M3U playlist (can reference external URLs)
    b"[playlist]",  # PLS playlist
    b"<!DOCTYPE",
    b"<html",
    b"<?xml",
    b"%PDF-",
    b"PK\x03\x04",
)


class AudioValidator:
    """Inspects local audio files via wave / PyAV without trusting filename or caller MIME."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate_audio_file(
        self,
        file_path: Path,
        *,
        original_filename: str | None = None,
    ) -> AudioMetadata:
        if not file_path.is_file():
            raise AudioValidationError(
                "Audio source file does not exist.", details={"path": str(file_path)}
            )
        if file_path.is_symlink():
            raise AudioValidationError("Audio source symlink is rejected for security.")

        name = original_filename or file_path.name
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported audio file extension '{ext or '(none)'}'.",
                details={"supported_extensions": sorted(SUPPORTED_AUDIO_EXTENSIONS.keys())},
            )
        container_label, canonical_mime = SUPPORTED_AUDIO_EXTENSIONS[ext]

        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise AudioValidationError("Uploaded audio file is empty.")
        max_bytes = int(self._settings.max_audio_upload_mb * 1024 * 1024)
        if size_bytes > max_bytes:
            raise AudioValidationError(
                f"Audio file size ({size_bytes} B) exceeds limit ({max_bytes} B).",
                details={"file_size_bytes": size_bytes, "max_bytes": max_bytes},
            )

        with file_path.open("rb") as f:
            header = f.read(64)
        for bad in _DISALLOWED_MAGIC_PREFIXES:
            if header.startswith(bad) or header.lstrip().startswith(bad):
                raise AudioValidationError(
                    "File header resembles non-audio executable, playlist, or document format."
                )

        # Check WAV header sanity early if .wav
        if ext == ".wav":
            if not header.startswith(b"RIFF") or header[8:12] != b"WAVE":
                raise AudioValidationError(
                    "File with .wav extension does not have RIFF/WAVE header."
                )
            try:
                with wave.open(str(file_path), "rb") as wf:
                    wf.getparams()
            except Exception as exc:
                raise AudioValidationError(f"Corrupted WAV container: {exc}") from exc

        import av

        warnings: list[str] = []
        container = None
        try:
            container = av.open(str(file_path), mode="r")
            audio_streams = list(container.streams.audio)
            if not audio_streams:
                raise AudioValidationError("Container contains zero audio streams.")

            # Reject real non-cover-art video streams (video belongs to Phase 9)
            for vs in container.streams.video:
                disp = getattr(vs, "disposition", None)
                is_attached = bool(disp and getattr(disp, "attached_pic", False))
                if not is_attached:
                    raise AudioValidationError(
                        "Files containing video streams are out of scope for audio-only ingestion."
                    )

            stream = audio_streams[0]
            codec_name = str(getattr(stream.codec_context, "name", "") or "").lower()
            if not codec_name or codec_name not in SUPPORTED_AUDIO_CODECS:
                raise AudioValidationError(
                    f"Unsupported or encrypted audio codec '{codec_name or 'unknown'}'.",
                    details={
                        "codec": codec_name,
                        "supported_codecs": sorted(SUPPORTED_AUDIO_CODECS),
                    },
                )

            sample_rate = int(getattr(stream.codec_context, "sample_rate", 0) or stream.rate or 0)
            channels = int(getattr(stream.codec_context, "channels", 0) or 0)
            if sample_rate <= 0 or sample_rate > self._settings.max_audio_sample_rate:
                raise AudioValidationError(
                    f"Audio sample rate ({sample_rate} Hz) is invalid or exceeds "
                    f"{self._settings.max_audio_sample_rate} Hz limit.",
                    details={"sample_rate": sample_rate},
                )
            if channels <= 0 or channels > self._settings.max_audio_channels:
                raise AudioValidationError(
                    f"Audio channel count ({channels}) is invalid or exceeds "
                    f"{self._settings.max_audio_channels} channel limit.",
                    details={"channels": channels},
                )

            timeline = CanonicalMediaTimeline.from_av_container(
                container, av_time_base=av.time_base
            )
            stream_tl = timeline.streams.get(int(stream.index))
            duration_ms = 0
            duration_source = "unknown"
            if stream_tl is not None and stream_tl.duration_ms and stream_tl.duration_ms > 0:
                duration_ms = stream_tl.duration_ms
                duration_source = "stream_header"
            elif timeline.container_duration_ms and timeline.container_duration_ms > 0:
                duration_ms = timeline.container_duration_ms
                duration_source = "container_header"
            else:
                warnings.append(
                    "Container duration metadata missing or unreliable; actual duration will be "
                    "bounded strictly during frame decoding."
                )

            max_dur_ms = int(self._settings.max_audio_duration_seconds * 1000)
            if duration_ms > max_dur_ms:
                raise AudioValidationError(
                    f"Declared audio duration ({duration_ms / 1000.0:.1f}s) exceeds "
                    f"{self._settings.max_audio_duration_seconds}s limit.",
                    details={"duration_ms": duration_ms, "max_duration_ms": max_dur_ms},
                )

            bitrate = getattr(container, "bit_rate", None) or getattr(
                stream.codec_context, "bit_rate", None
            )
            bitrate_int = int(bitrate) if bitrate and bitrate > 0 else None

            return AudioMetadata(
                container_format=container_label,
                codec=codec_name,
                duration_ms=max(0, duration_ms),
                duration_source=duration_source,
                sample_rate=sample_rate,
                channels=channels,
                bitrate=bitrate_int,
                stream_index=int(stream.index),
                file_size_bytes=size_bytes,
                media_type=canonical_mime,
                decoder_backend="pyav",
                warnings=warnings,
                timeline_metadata=timeline.to_dict(),
            )
        except AudioValidationError:
            raise
        except Exception as exc:
            raise AudioValidationError(
                f"Failed to validate audio container '{name}': {exc}",
                details={"filename": name},
            ) from exc
        finally:
            if container is not None:
                container.close()
