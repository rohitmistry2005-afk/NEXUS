"""Bounded incremental video decoder using canonical PTS timelines & low-RAM scene preview."""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import GenerationCancelledError, VideoDecodingError
from backend.app.media.contracts import TimestampProvenance
from backend.app.media.timeline import CanonicalMediaTimeline, exact_pts_to_ms
from backend.app.video.contracts import SampledVideoFrameDraft, VideoMetadata
from backend.app.video.frame_processor import VideoFrameProcessor
from backend.app.video.frame_sampler import AdaptiveFrameSampler


@dataclass
class VideoDecodeOutcome:
    """Bounded decoded frame drafts and complete timeline/corruption telemetry."""

    frames: list[SampledVideoFrameDraft] = field(default_factory=list)
    decoded_frame_count: int = 0
    observed_duration_ms: int = 0
    stream_start_ms: int = 0
    container_origin_ms: int = 0
    timing_provenance: str = TimestampProvenance.PTS_DERIVED.value
    corrupted_packet_count: int = 0
    estimated_lost_ms: int = 0
    missing_ranges: list[dict[str, Any]] = field(default_factory=list)
    discontinuities: list[dict[str, Any]] = field(default_factory=list)
    frame_sampling_policy: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _apply_rotation(img: Image.Image, rotation_degrees: int) -> Image.Image:
    if rotation_degrees == 90:
        return img.rotate(-90, expand=True)
    if rotation_degrees == 180:
        return img.rotate(180, expand=True)
    if rotation_degrees == 270:
        return img.rotate(90, expand=True)
    return img


class BoundedVideoDecoder:
    """Streams PyAV video packets sequentially using 64x36 previews until a frame is sampled."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def decode_sampled_frames(
        self,
        file_path: Path,
        *,
        metadata: VideoMetadata,
        knowledge_base_id: str,
        source_id: str,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> VideoDecodeOutcome:
        import av

        active_limit_s = float(
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.video_decode_timeout_seconds
        )
        max_dur_ms = int(self._settings.max_video_duration_seconds * 1000)

        sampler = AdaptiveFrameSampler(
            declared_duration_ms=metadata.duration_ms,
            max_retained_frames=self._settings.video_max_retained_frames,
            target_interval_seconds=self._settings.video_target_sampling_interval_seconds,
            scene_diff_threshold=self._settings.video_scene_diff_threshold,
        )
        frame_proc = VideoFrameProcessor(self._settings)
        outcome = VideoDecodeOutcome(warnings=list(metadata.warnings))

        container = None
        active_decode_elapsed_s = 0.0
        slice_start = time.monotonic()

        last_frame_ms: int | None = None
        last_pkt_pts_ms: int | None = None
        saw_missing_pts = False
        pending_tail: tuple[Any, int, int | None, str] | None = None

        try:
            container = av.open(str(file_path), mode="r")
            streams = [s for s in container.streams.video if s.index == metadata.video_stream_index]
            vstream = streams[0] if streams else container.streams.video[0]
            timeline = CanonicalMediaTimeline.from_av_container(
                container, av_time_base=av.time_base
            )
            v_info = timeline.streams.get(int(vstream.index))
            stream_start_ms = v_info.start_time_ms if v_info is not None else 0
            outcome.stream_start_ms = stream_start_ms
            outcome.container_origin_ms = timeline.container_origin_ms
            default_prov = (
                v_info.timing_provenance.value
                if v_info is not None
                else TimestampProvenance.SAMPLE_ESTIMATED.value
            )
            fps_est = metadata.fps if metadata.fps > 0.0 else 25.0
            step_fallback_ms = max(1, int(round(1000.0 / fps_est)))

            def _to_rgb(av_frame: Any) -> Image.Image:
                w = int(getattr(av_frame, "width", metadata.width) or metadata.width)
                h = int(getattr(av_frame, "height", metadata.height) or metadata.height)
                if (w * h) > int(self._settings.max_decoded_pixels):
                    raise VideoDecodingError(
                        f"Decoded video frame {w}x{h} exceeds max_decoded_pixels.",
                        details={"width": w, "height": h},
                    )
                img = av_frame.to_image()
                if img.mode != "RGB":
                    img = img.convert("RGB")
                return _apply_rotation(img, metadata.rotation_degrees)

            for packet in container.demux(vstream):
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelledError("Video decoding cancelled.")
                now = time.monotonic()
                if (active_decode_elapsed_s + (now - slice_start)) > active_limit_s:
                    raise VideoDecodingError(
                        "Video decoding exceeded configured timeout ceiling.",
                        details={"timeout_seconds": active_limit_s},
                    )

                pkt_pts_ms: int | None = None
                if packet.pts is not None and v_info is not None:
                    pkt_pts_ms, _ = timeline.pts_to_source_ms(vstream.index, packet.pts)
                pkt_dur_ms = (
                    exact_pts_to_ms(packet.duration, v_info.time_base)
                    if packet.duration is not None and packet.duration > 0 and v_info
                    else step_fallback_ms
                )

                try:
                    frames = packet.decode()
                except Exception as exc:
                    outcome.corrupted_packet_count += 1
                    fallback = last_frame_ms if last_frame_ms is not None else last_pkt_pts_ms
                    est_start = pkt_pts_ms if pkt_pts_ms is not None else fallback
                    est_end = (est_start + pkt_dur_ms) if est_start is not None else None
                    outcome.estimated_lost_ms += pkt_dur_ms
                    timeline.record_gap(
                        stream_index=vstream.index,
                        start_ms=est_start,
                        end_ms=est_end,
                        estimated_lost_ms=pkt_dur_ms,
                        reason=f"corrupt_video_packet: {str(exc)[:120]}",
                    )
                    if outcome.corrupted_packet_count > 30:
                        raise VideoDecodingError(
                            f"Too many corrupted video packets ({outcome.corrupted_packet_count}): "
                            f"{exc}"
                        ) from exc
                    continue

                if pkt_pts_ms is not None:
                    last_pkt_pts_ms = pkt_pts_ms

                for frame in frames:
                    if cancel_event is not None and cancel_event.is_set():
                        raise GenerationCancelledError("Video decoding cancelled.")

                    raw_pts = frame.pts if frame.pts is not None else packet.pts
                    if raw_pts is not None:
                        ts_ms, f_prov = timeline.pts_to_source_ms(vstream.index, raw_pts)
                    else:
                        saw_missing_pts = True
                        est = stream_start_ms + (outcome.decoded_frame_count * step_fallback_ms)
                        ts_ms = max(0, est)
                        f_prov = TimestampProvenance.SAMPLE_ESTIMATED

                    if ts_ms > max_dur_ms + 2000:
                        raise VideoDecodingError(
                            f"Decoded video timestamp ({ts_ms / 1000.0:.1f}s) exceeded "
                            f"{self._settings.max_video_duration_seconds}s ceiling.",
                            details={"timestamp_ms": ts_ms, "max_duration_ms": max_dur_ms},
                        )

                    if last_frame_ms is not None:
                        delta_ms = ts_ms - last_frame_ms
                        if delta_ms < -250 and raw_pts is not None:
                            timeline.record_discontinuity(
                                stream_index=vstream.index,
                                stream_kind="video",
                                expected_ms=last_frame_ms + step_fallback_ms,
                                actual_ms=ts_ms,
                                reason="backward_pts_jump",
                            )
                            # Keep monotonic timestamp for downstream timeline indices
                            ts_ms = last_frame_ms + step_fallback_ms
                        elif delta_ms > 2000 and raw_pts is not None:
                            timeline.record_discontinuity(
                                stream_index=vstream.index,
                                stream_kind="video",
                                expected_ms=last_frame_ms + step_fallback_ms,
                                actual_ms=ts_ms,
                                reason="pts_timeline_gap",
                            )

                    # Lightweight 64x36 grayscale luma downsample (<2.4 KB RAM) for scene diff
                    tiny_gray = frame.reformat(width=64, height=36, format="gray8")
                    thumb_arr = tiny_gray.to_ndarray().copy()

                    dur_hint = (
                        exact_pts_to_ms(frame.duration, v_info.time_base)
                        if getattr(frame, "duration", None) and frame.duration > 0 and v_info
                        else step_fallback_ms
                    )
                    is_first = outcome.decoded_frame_count == 0
                    decision = sampler.evaluate_frame(
                        timestamp_ms=ts_ms,
                        thumb_gray=thumb_arr,
                        is_first_decoded=is_first,
                    )

                    outcome.decoded_frame_count += 1
                    outcome.observed_duration_ms = max(
                        outcome.observed_duration_ms, ts_ms + dur_hint
                    )
                    last_frame_ms = ts_ms

                    if decision.should_keep:
                        pending_tail = None
                        active_decode_elapsed_s += time.monotonic() - slice_start
                        rgb = _to_rgb(frame)
                        draft = frame_proc.process_frame(
                            rgb_image=rgb,
                            frame_index=len(outcome.frames),
                            timestamp_ms=ts_ms,
                            duration_hint_ms=dur_hint,
                            timing_provenance=f_prov.value,
                            extraction_reason=decision.reason,
                            scene_score=decision.scene_score,
                            knowledge_base_id=knowledge_base_id,
                            source_id=source_id,
                        )
                        outcome.frames.append(draft)
                        slice_start = time.monotonic()
                    else:
                        # Keep only latest skipped frame reference for optional tail capture
                        pending_tail = (frame, ts_ms, dur_hint, f_prov.value)

            # Retain closing frame cleanly if distinct from final sampled anchor
            if pending_tail is not None:
                t_frame, t_ts, t_dur, t_prov = pending_tail
                if sampler.can_keep_tail_frame(t_ts):
                    rgb = _to_rgb(t_frame)
                    draft = frame_proc.process_frame(
                        rgb_image=rgb,
                        frame_index=len(outcome.frames),
                        timestamp_ms=t_ts,
                        duration_hint_ms=t_dur,
                        timing_provenance=t_prov,
                        extraction_reason="tail",
                        scene_score=0.0,
                        knowledge_base_id=knowledge_base_id,
                        source_id=source_id,
                    )
                    outcome.frames.append(draft)

            if outcome.decoded_frame_count == 0 or not outcome.frames:
                raise VideoDecodingError("No decodable video frames found in container.")

            # Backfill duration_hint_ms of kept frames to span until next sampled frame cleanly
            for i in range(len(outcome.frames) - 1):
                span = outcome.frames[i + 1].timestamp_ms - outcome.frames[i].timestamp_ms
                outcome.frames[i].duration_hint_ms = max(1, span)
            if outcome.frames:
                last_f = outcome.frames[-1]
                tail_span = max(1, outcome.observed_duration_ms - last_f.timestamp_ms)
                last_f.duration_hint_ms = max(last_f.duration_hint_ms or 1, tail_span)

            outcome.timing_provenance = (
                TimestampProvenance.SAMPLE_ESTIMATED.value if saw_missing_pts else default_prov
            )
            outcome.missing_ranges = [g.to_dict() for g in timeline.gaps]
            outcome.discontinuities = [d.to_dict() for d in timeline.discontinuities]
            outcome.frame_sampling_policy = sampler.policy_summary()
            if outcome.corrupted_packet_count > 0:
                outcome.warnings.append(
                    f"Skipped {outcome.corrupted_packet_count} corrupted video packet(s) "
                    f"(estimated lost duration: {outcome.estimated_lost_ms} ms)."
                )
            return outcome
        except (VideoDecodingError, GenerationCancelledError):
            raise
        except Exception as exc:
            raise VideoDecodingError(f"Video stream decoding failed: {exc}") from exc
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
