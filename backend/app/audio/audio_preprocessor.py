"""Audio preprocessing & waveform sanity checks (timeline-preserving, non-destructive)."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from backend.app.audio.contracts import DecodedAudioWindow
from backend.app.core.config import Settings
from backend.app.core.exceptions import AudioDecodingError, GenerationCancelledError


@dataclass(frozen=True)
class PreprocessedWindow:
    """Validated 16 kHz mono float32 window with conservative energy telemetry."""

    window: DecodedAudioWindow
    clipped_samples: int
    replaced_non_finite: int
    is_near_silence: bool
    config: dict[str, object]


class AudioPreprocessor:
    """Validates bounded waveform arrays without altering source timestamps."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def prepare_window(
        self,
        window: DecodedAudioWindow,
        *,
        cancel_event: threading.Event | None = None,
        silence_rms_threshold: float = 1e-4,
    ) -> PreprocessedWindow:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Audio preprocessing cancelled.")
        if window.sample_rate != self._settings.audio_target_sample_rate:
            raise AudioDecodingError(
                f"Expected {self._settings.audio_target_sample_rate} Hz window, "
                f"got {window.sample_rate} Hz."
            )

        arr = np.asarray(window.samples, dtype=np.float32)
        if arr.ndim != 1:
            raise AudioDecodingError("Decoded audio window must be 1D mono.")

        finite_mask = np.isfinite(arr)
        replaced_non_finite = int(len(arr) - int(np.count_nonzero(finite_mask)))
        if replaced_non_finite > 0:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        clipped = int(np.count_nonzero((arr > 1.0) | (arr < -1.0)))
        if clipped > 0:
            arr = np.clip(arr, -1.0, 1.0).astype(np.float32)

        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64)))) if len(arr) else 0.0
        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        is_near_silence = rms < silence_rms_threshold and peak < (silence_rms_threshold * 10.0)

        norm_win = DecodedAudioWindow(
            window_index=window.window_index,
            start_ms=window.start_ms,
            end_ms=window.end_ms,
            sample_rate=window.sample_rate,
            samples=arr,
            rms_amplitude=round(rms, 6),
            peak_amplitude=round(peak, 6),
            overlap_prefix_ms=window.overlap_prefix_ms,
        )
        return PreprocessedWindow(
            window=norm_win,
            clipped_samples=clipped,
            replaced_non_finite=replaced_non_finite,
            is_near_silence=is_near_silence,
            config={
                "target_sample_rate": self._settings.audio_target_sample_rate,
                "target_channels": self._settings.audio_target_channels,
                "silence_trimmed": False,
                "aggressive_denoising": False,
                "clipping_guard": "[-1.0, 1.0]",
            },
        )
