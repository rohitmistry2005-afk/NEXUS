"""Bounded incremental audio decoder producing PTS-aligned 16 kHz mono float32 windows."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.audio.contracts import AudioMetadata, DecodedAudioWindow
from backend.app.core.config import Settings
from backend.app.core.exceptions import AudioDecodingError, GenerationCancelledError
from backend.app.media.contracts import TimestampProvenance
from backend.app.media.timeline import CanonicalMediaTimeline, exact_pts_to_ms


@dataclass
class AudioDecodeSummary:
    """Cumulative telemetry emitted by BoundedAudioDecoder after streaming completes."""

    decoded_sample_count: int = 0
    decoded_duration_ms: int = 0
    stream_start_ms: int = 0
    container_origin_ms: int = 0
    timing_provenance: str = TimestampProvenance.PTS_DERIVED.value
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    window_count: int = 0
    missing_ranges: list[dict[str, Any]] = field(default_factory=list)
    discontinuities: list[dict[str, Any]] = field(default_factory=list)
    active_decode_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


class BoundedAudioDecoder:
    """Streams audio frames incrementally with canonical PTS alignment & paused-yield timeouts."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.last_decode_stats: AudioDecodeSummary = AudioDecodeSummary()

    def iter_windows(
        self,
        file_path: Path,
        *,
        metadata: AudioMetadata,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
        overall_timeout_seconds: float | None = None,
    ) -> Iterator[DecodedAudioWindow]:
        """Yield bounded mono 16 kHz float32 windows aligned to the canonical source timeline."""
        import av

        target_sr = self._settings.audio_target_sample_rate
        win_samples = int(self._settings.whisper_window_seconds * target_sr)
        overlap_samples = min(
            int(self._settings.whisper_overlap_seconds * target_sr),
            win_samples // 3,
        )
        max_total_samples = int(self._settings.max_audio_duration_seconds * target_sr)
        active_limit_s = float(
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.audio_decode_timeout_seconds
        )
        overall_deadline = (
            (time.monotonic() + float(overall_timeout_seconds))
            if overall_timeout_seconds is not None
            else None
        )

        stats = AudioDecodeSummary()
        self.last_decode_stats = stats
        container = None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

        buf = np.empty(0, dtype=np.float32)
        buf_pts_ms: int | None = None
        overlap_carry_samples = 0
        total_emitted_new_samples = 0
        window_index = 0
        last_pkt_pts_ms: int | None = None
        last_frame_end_ms: int | None = None
        saw_missing_pts = False
        corrupt_in_window = 0
        lost_ms_in_window = 0
        active_decode_elapsed_s = 0.0
        slice_start = time.monotonic()

        def _check_limits() -> None:
            nonlocal active_decode_elapsed_s
            now = time.monotonic()
            if (active_decode_elapsed_s + (now - slice_start)) > active_limit_s:
                raise AudioDecodingError(
                    "Active audio decoding exceeded configured deadline.",
                    details={"active_decode_timeout_s": active_limit_s},
                )
            if overall_deadline is not None and now > overall_deadline:
                raise AudioDecodingError("Overall audio job exceeded deadline.")

        def _make_window(
            chunk: np.ndarray,
            start_ms: int,
            prefix_ms: int,
            prov: str,
            c_pkts: int,
            lost_ms: int,
            timeline: CanonicalMediaTimeline,
        ) -> DecodedAudioWindow:
            if not np.all(np.isfinite(chunk)):
                chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if len(chunk) else 0.0
            peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
            dur_ms = int(round((len(chunk) / float(target_sr)) * 1000.0))
            return DecodedAudioWindow(
                window_index=window_index,
                start_ms=max(0, start_ms),
                end_ms=max(max(0, start_ms) + 1, max(0, start_ms) + dur_ms),
                sample_rate=target_sr,
                samples=chunk,
                rms_amplitude=round(rms, 6),
                peak_amplitude=round(peak, 6),
                overlap_prefix_ms=prefix_ms,
                timing_provenance=prov,
                corrupt_packets_in_window=c_pkts,
                estimated_lost_ms=lost_ms,
                gaps=[g.to_dict() for g in timeline.gaps[-5:]],
                discontinuities=[d.to_dict() for d in timeline.discontinuities[-5:]],
            )

        try:
            container = av.open(str(file_path), mode="r")
            streams = [s for s in container.streams.audio if s.index == metadata.stream_index]
            stream = streams[0] if streams else container.streams.audio[0]
            timeline = CanonicalMediaTimeline.from_av_container(
                container, av_time_base=av.time_base
            )
            stream_info = timeline.streams.get(int(stream.index))
            stream_start_ms = stream_info.start_time_ms if stream_info is not None else 0
            stats.stream_start_ms = stream_start_ms
            stats.container_origin_ms = timeline.container_origin_ms
            default_prov = (
                stream_info.timing_provenance.value
                if stream_info is not None
                else TimestampProvenance.SAMPLE_ESTIMATED.value
            )

            for packet in container.demux(stream):
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Audio decoding cancelled.")
                _check_limits()

                pkt_pts_ms: int | None = None
                if packet.pts is not None:
                    pkt_pts_ms, _ = timeline.pts_to_source_ms(stream.index, packet.pts)
                pkt_dur_ms = (
                    exact_pts_to_ms(packet.duration, stream_info.time_base)
                    if packet.duration is not None and packet.duration > 0 and stream_info
                    else 20
                )

                try:
                    frames = packet.decode()
                except Exception as exc:
                    stats.corrupted_packet_count += 1
                    corrupt_in_window += 1
                    fallback_ms = (
                        last_frame_end_ms
                        if last_frame_end_ms is not None
                        else last_pkt_pts_ms
                    )
                    est_start = pkt_pts_ms if pkt_pts_ms is not None else fallback_ms
                    est_end = (est_start + pkt_dur_ms) if est_start is not None else None
                    stats.estimated_lost_ms += pkt_dur_ms
                    lost_ms_in_window += pkt_dur_ms
                    timeline.record_gap(
                        stream_index=stream.index,
                        start_ms=est_start,
                        end_ms=est_end,
                        estimated_lost_ms=pkt_dur_ms,
                        reason=f"corrupt_packet: {str(exc)[:120]}",
                    )
                    if stats.corrupted_packet_count > 25:
                        raise AudioDecodingError(
                            f"Too many corrupted audio packets "
                            f"({stats.corrupted_packet_count}): {exc}"
                        ) from exc
                    continue

                if pkt_pts_ms is not None:
                    last_pkt_pts_ms = pkt_pts_ms

                for frame in frames:
                    raw_frame_pts = frame.pts if frame.pts is not None else packet.pts
                    frame_src_ms: int
                    if raw_frame_pts is not None:
                        frame_src_ms, _ = timeline.pts_to_source_ms(
                            stream.index, raw_frame_pts
                        )
                    else:
                        saw_missing_pts = True
                        est_ms = int(
                            round((stats.decoded_sample_count / float(target_sr)) * 1000.0)
                        )
                        frame_src_ms = max(0, stream_start_ms + est_ms)

                    # Detect PTS timeline jumps/gaps/non-monotonic shifts against prior decoded end
                    if last_frame_end_ms is not None:
                        gap_ms = frame_src_ms - last_frame_end_ms
                        if abs(gap_ms) > 400 and raw_frame_pts is not None:
                            reason = "backward_pts_jump" if gap_ms < 0 else "pts_timeline_gap"
                            timeline.record_discontinuity(
                                stream_index=stream.index,
                                stream_kind="audio",
                                expected_ms=last_frame_end_ms,
                                actual_ms=frame_src_ms,
                                reason=reason,
                            )
                            # Reset buffer PTS anchor across significant positive gap
                            if gap_ms > 400 and len(buf) == 0:
                                buf_pts_ms = frame_src_ms

                    out_frames = resampler.resample(frame)
                    for of in out_frames:
                        arr = of.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if len(arr) == 0:
                            continue
                        if buf_pts_ms is None:
                            buf_pts_ms = frame_src_ms
                        stats.decoded_sample_count += len(arr)
                        of_dur_ms = int(round((len(arr) / float(target_sr)) * 1000.0))
                        last_frame_end_ms = frame_src_ms + max(1, of_dur_ms)

                        if stats.decoded_sample_count > max_total_samples:
                            max_s = self._settings.max_audio_duration_seconds
                            raise AudioDecodingError(
                                f"Decoded audio samples ({stats.decoded_sample_count}) exceeded "
                                f"{max_s}s duration ceiling.",
                                details={"max_duration_seconds": max_s},
                            )
                        buf = np.concatenate((buf, arr)) if len(buf) else arr.copy()

                        while len(buf) >= win_samples:
                            chunk = buf[:win_samples].copy()
                            new_emitted_ms = int(
                                round((total_emitted_new_samples / float(target_sr)) * 1000.0)
                            )
                            win_start_ms = (
                                buf_pts_ms
                                if buf_pts_ms is not None
                                else max(0, stream_start_ms + new_emitted_ms)
                            )
                            prefix_ms = (
                                int(round((overlap_carry_samples / float(target_sr)) * 1000.0))
                                if window_index > 0 and overlap_carry_samples > 0
                                else 0
                            )
                            prov = (
                                TimestampProvenance.SAMPLE_ESTIMATED.value
                                if saw_missing_pts
                                else default_prov
                            )
                            win_obj = _make_window(
                                chunk,
                                win_start_ms,
                                prefix_ms,
                                prov,
                                corrupt_in_window,
                                lost_ms_in_window,
                                timeline,
                            )
                            corrupt_in_window = 0
                            lost_ms_in_window = 0

                            # Pause active decode clock across caller inference yield
                            active_decode_elapsed_s += time.monotonic() - slice_start
                            yield win_obj
                            slice_start = time.monotonic()

                            window_index += 1
                            stats.window_count = window_index
                            step = max(1, win_samples - overlap_samples)
                            carry = len(chunk) - step
                            new_consumed = max(0, step - overlap_carry_samples)
                            total_emitted_new_samples += new_consumed
                            overlap_carry_samples = max(0, carry)
                            buf = buf[step:].copy()
                            if len(buf) == 0:
                                buf_pts_ms = None
                            elif buf_pts_ms is not None:
                                step_ms = int(round((step / float(target_sr)) * 1000.0))
                                buf_pts_ms += step_ms

            # Flush resampler tail
            for of in resampler.resample(None):
                arr = of.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if len(arr):
                    if buf_pts_ms is None:
                        buf_pts_ms = (
                            last_frame_end_ms
                            if last_frame_end_ms is not None
                            else max(
                                0,
                                stream_start_ms
                                + int(
                                    round((stats.decoded_sample_count / float(target_sr)) * 1000.0)
                                ),
                            )
                        )
                    stats.decoded_sample_count += len(arr)
                    if stats.decoded_sample_count > max_total_samples:
                        raise AudioDecodingError("Decoded audio flush exceeded duration ceiling.")
                    buf = np.concatenate((buf, arr)) if len(buf) else arr.copy()

            # Emit tail ONLY while genuine unprocessed samples remain beyond carried overlap
            while len(buf) > overlap_carry_samples:
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Audio decoding cancelled during tail flush.")
                _check_limits()
                if len(buf) >= win_samples:
                    chunk = buf[:win_samples].copy()
                    step = max(1, win_samples - overlap_samples)
                    next_carry = max(0, len(chunk) - step)
                else:
                    chunk = buf.copy()
                    step = len(buf)
                    next_carry = 0

                win_start_ms = (
                    buf_pts_ms
                    if buf_pts_ms is not None
                    else max(
                        0,
                        stream_start_ms
                        + int(round((total_emitted_new_samples / float(target_sr)) * 1000.0)),
                    )
                )
                prefix_ms = (
                    int(round((overlap_carry_samples / float(target_sr)) * 1000.0))
                    if window_index > 0 and overlap_carry_samples > 0
                    else 0
                )
                prov = (
                    TimestampProvenance.SAMPLE_ESTIMATED.value if saw_missing_pts else default_prov
                )
                win_obj = _make_window(
                    chunk,
                    win_start_ms,
                    prefix_ms,
                    prov,
                    corrupt_in_window,
                    lost_ms_in_window,
                    timeline,
                )
                corrupt_in_window = 0
                lost_ms_in_window = 0

                active_decode_elapsed_s += time.monotonic() - slice_start
                yield win_obj
                slice_start = time.monotonic()

                window_index += 1
                stats.window_count = window_index
                overlap_carry_samples = next_carry
                buf = buf[step:].copy() if step < len(buf) else np.empty(0, dtype=np.float32)
                if len(buf) == 0:
                    buf_pts_ms = None
                elif buf_pts_ms is not None:
                    buf_pts_ms += int(round((step / float(target_sr)) * 1000.0))

            if stats.decoded_sample_count == 0:
                raise AudioDecodingError("Decoded zero PCM samples from audio stream.")

            active_decode_elapsed_s += time.monotonic() - slice_start
            stats.active_decode_ms = round(active_decode_elapsed_s * 1000.0, 2)
            stats.decoded_duration_ms = int(
                round((stats.decoded_sample_count / float(target_sr)) * 1000.0)
            )
            stats.timing_provenance = (
                TimestampProvenance.SAMPLE_ESTIMATED.value if saw_missing_pts else default_prov
            )
            stats.missing_ranges = [g.to_dict() for g in timeline.gaps]
            stats.discontinuities = [d.to_dict() for d in timeline.discontinuities]
            if stats.corrupted_packet_count > 0:
                stats.warnings.append(
                    f"Skipped {stats.corrupted_packet_count} corrupted packet(s) "
                    f"(estimated lost duration: {stats.estimated_lost_ms} ms)."
                )
            if stats.discontinuities:
                stats.warnings.append(
                    f"Detected {len(stats.discontinuities)} media PTS discontinuity event(s)."
                )
        except (AudioDecodingError, GenerationCancelledError):
            raise
        except Exception as exc:
            raise AudioDecodingError(f"Audio stream decoding failed: {exc}") from exc
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
