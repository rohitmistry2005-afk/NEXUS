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
            timing_provenance=window.timing_provenance,
            corrupt_packets_in_window=window.corrupt_packets_in_window,
            estimated_lost_ms=window.estimated_lost_ms,
            gaps=list(window.gaps),
            discontinuities=list(window.discontinuities),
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

    def segment_active_regions(
        self,
        window: DecodedAudioWindow,
        *,
        frame_ms: int = 100,
        min_silence_ms: int = 800,
        pad_ms: int = 200,
        rms_threshold: float = 8e-4,
    ) -> list[tuple[int, int, np.ndarray]]:
        """Split a 30s window across long silence gaps while preserving exact ms offsets."""
        samples = window.samples
        sr = max(1, int(window.sample_rate))
        if len(samples) == 0:
            return []

        frame_samples = max(160, int(round((frame_ms / 1000.0) * sr)))
        n_frames = (len(samples) + frame_samples - 1) // frame_samples
        active = np.zeros(n_frames, dtype=bool)
        for fi in range(n_frames):
            seg = samples[fi * frame_samples : (fi + 1) * frame_samples]
            if len(seg) == 0:
                continue
            f_rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
            f_peak = float(np.max(np.abs(seg)))
            if f_rms >= rms_threshold or f_peak >= (rms_threshold * 4.0):
                active[fi] = True

        if not np.any(active):
            return []

        # Collect raw active frame runs
        runs: list[list[int]] = []
        idx = 0
        while idx < n_frames:
            if not active[idx]:
                idx += 1
                continue
            end_idx = idx
            while end_idx < n_frames and active[end_idx]:
                end_idx += 1
            runs.append([idx, end_idx])
            idx = end_idx

        # Merge short silences (< min_silence_ms) between runs
        min_sil_frames = max(1, int(round(min_silence_ms / float(frame_ms))))
        merged: list[list[int]] = []
        for r_s, r_e in runs:
            if merged and (r_s - merged[-1][1]) < min_sil_frames:
                merged[-1][1] = r_e
            else:
                merged.append([r_s, r_e])

        # Pad margins cleanly without changing underlying waveform samples
        pad_frames = max(0, int(round(pad_ms / float(frame_ms))))
        padded: list[list[int]] = []
        for r_s, r_e in merged:
            ps = max(0, r_s - pad_frames)
            pe = min(n_frames, r_e + pad_frames)
            if padded and ps <= padded[-1][1]:
                padded[-1][1] = max(padded[-1][1], pe)
            else:
                padded.append([ps, pe])

        regions: list[tuple[int, int, np.ndarray]] = []
        for ps, pe in padded:
            s_idx = min(len(samples), ps * frame_samples)
            e_idx = min(len(samples), pe * frame_samples)
            if e_idx <= s_idx:
                continue
            off_ms = int(round((s_idx / float(sr)) * 1000.0))
            end_off_ms = max(off_ms + 1, int(round((e_idx / float(sr)) * 1000.0)))
            regions.append((off_ms, end_off_ms, samples[s_idx:e_idx]))
        return regions
