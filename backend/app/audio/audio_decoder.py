"""Bounded incremental audio decoder producing 16 kHz mono float32 windows via PyAV."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from backend.app.audio.contracts import AudioMetadata, DecodedAudioWindow
from backend.app.core.config import Settings
from backend.app.core.exceptions import AudioDecodingError, GenerationCancelledError


class BoundedAudioDecoder:
    """Streams audio frames incrementally with strict sample, duration, deadline, & memory caps."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def iter_windows(
        self,
        file_path: Path,
        *,
        metadata: AudioMetadata,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> Iterator[DecodedAudioWindow]:
        """Yield bounded mono 16 kHz float32 windows in O(window_size) memory."""
        import av

        target_sr = self._settings.audio_target_sample_rate
        win_samples = int(self._settings.whisper_window_seconds * target_sr)
        overlap_samples = min(
            int(self._settings.whisper_overlap_seconds * target_sr),
            win_samples // 3,
        )
        max_total_samples = int(self._settings.max_audio_duration_seconds * target_sr)
        deadline = time.monotonic() + float(
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.audio_decode_timeout_seconds
        )

        container = None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

        buf = np.empty(0, dtype=np.float32)
        total_emitted_samples = 0
        total_decoded_samples = 0
        window_index = 0
        corrupt_packets = 0

        def _make_window(
            chunk: np.ndarray, start_sample: int, prefix_ms: int
        ) -> DecodedAudioWindow:
            # Validate finiteness strictly without fabricating samples
            if not np.all(np.isfinite(chunk)):
                chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if len(chunk) else 0.0
            peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
            start_ms = int(round((start_sample / float(target_sr)) * 1000.0))
            end_ms = int(round(((start_sample + len(chunk)) / float(target_sr)) * 1000.0))
            return DecodedAudioWindow(
                window_index=window_index,
                start_ms=start_ms,
                end_ms=max(start_ms + 1, end_ms),
                sample_rate=target_sr,
                samples=chunk,
                rms_amplitude=round(rms, 6),
                peak_amplitude=round(peak, 6),
                overlap_prefix_ms=prefix_ms,
            )

        try:
            container = av.open(str(file_path), mode="r")
            streams = [s for s in container.streams.audio if s.index == metadata.stream_index]
            stream = streams[0] if streams else container.streams.audio[0]

            for packet in container.demux(stream):
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Audio decoding cancelled.")
                if time.monotonic() > deadline:
                    raise AudioDecodingError("Audio decoding exceeded configured deadline.")

                try:
                    frames = packet.decode()
                except Exception as exc:
                    corrupt_packets += 1
                    if corrupt_packets > 25:
                        raise AudioDecodingError(
                            f"Too many corrupted audio packets ({corrupt_packets}): {exc}"
                        ) from exc
                    continue

                for frame in frames:
                    out_frames = resampler.resample(frame)
                    for of in out_frames:
                        arr = of.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if len(arr) == 0:
                            continue
                        total_decoded_samples += len(arr)
                        if total_decoded_samples > max_total_samples:
                            max_s = self._settings.max_audio_duration_seconds
                            raise AudioDecodingError(
                                f"Decoded audio samples ({total_decoded_samples}) exceeded "
                                f"{max_s}s duration ceiling.",
                                details={"max_duration_seconds": max_s},
                            )
                        buf = np.concatenate((buf, arr)) if len(buf) else arr.copy()

                        while len(buf) >= win_samples:
                            chunk = buf[:win_samples].copy()
                            prefix_ms = (
                                int(round((overlap_samples / float(target_sr)) * 1000.0))
                                if window_index > 0
                                else 0
                            )
                            yield _make_window(chunk, total_emitted_samples, prefix_ms)
                            window_index += 1
                            step = max(1, win_samples - overlap_samples)
                            total_emitted_samples += step
                            buf = buf[step:].copy()

            # Flush resampler tail
            for of in resampler.resample(None):
                arr = of.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if len(arr):
                    total_decoded_samples += len(arr)
                    if total_decoded_samples > max_total_samples:
                        raise AudioDecodingError("Decoded audio flush exceeded duration ceiling.")
                    buf = np.concatenate((buf, arr)) if len(buf) else arr.copy()

            while len(buf) > 0:
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Audio decoding cancelled during tail flush.")
                if len(buf) >= win_samples:
                    chunk = buf[:win_samples].copy()
                    step = max(1, win_samples - overlap_samples)
                else:
                    chunk = buf.copy()
                    step = len(buf)
                prefix_ms = (
                    int(round((overlap_samples / float(target_sr)) * 1000.0))
                    if window_index > 0
                    else 0
                )
                yield _make_window(chunk, total_emitted_samples, prefix_ms)
                window_index += 1
                total_emitted_samples += step
                buf = buf[step:].copy() if step < len(buf) else np.empty(0, dtype=np.float32)

            if total_decoded_samples == 0:
                raise AudioDecodingError("Decoded zero PCM samples from audio stream.")
        except (AudioDecodingError, GenerationCancelledError):
            raise
        except Exception as exc:
            raise AudioDecodingError(f"Audio stream decoding failed: {exc}") from exc
        finally:
            if container is not None:
                container.close()
