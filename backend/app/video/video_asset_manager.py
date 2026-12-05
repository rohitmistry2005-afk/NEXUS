"""End-to-end orchestrator coordinating Phase 9 video validation, sampling, OCR, & speech."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.video.contracts import VideoMetadata, VideoProcessingResult
from backend.app.video.video_audio_processor import VideoAudioProcessor
from backend.app.video.video_decoder import BoundedVideoDecoder
from backend.app.video.video_ocr_processor import VideoOcrProcessor
from backend.app.video.video_validator import VideoValidator
from backend.app.vision.ocr_engine import TesseractOcrEngine


class VideoAssetManager:
    """Runs bounded video frame extraction, deduplication, OCR, & optional Whisper ASR."""

    def __init__(
        self,
        settings: Settings,
        *,
        ocr_engine: TesseractOcrEngine | None = None,
    ) -> None:
        self._settings = settings
        self._validator = VideoValidator(settings)
        self._decoder = BoundedVideoDecoder(settings)
        self._ocr = VideoOcrProcessor(settings, ocr_engine=ocr_engine)
        self._audio = VideoAudioProcessor(settings)

    def validate(
        self, file_path: Path, *, original_filename: str | None = None
    ) -> VideoMetadata:
        return self._validator.validate_video_file(
            file_path, original_filename=original_filename
        )

    def process_video(
        self,
        *,
        file_path: Path,
        original_filename: str | None = None,
        knowledge_base_id: str,
        source_id: str,
        model_manager: ModelManager | None = None,
        requested_language: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VideoProcessingResult:
        """Execute full Phase 9 validation, adaptive frame sampling, bounded OCR, & optional ASR."""
        started = time.perf_counter()
        metadata = self.validate(file_path, original_filename=original_filename)

        decode_out = self._decoder.decode_sampled_frames(
            file_path,
            metadata=metadata,
            knowledge_base_id=knowledge_base_id,
            source_id=source_id,
            cancel_event=cancel_event,
        )

        ocr_out = self._ocr.extract_frames_ocr(
            decode_out.frames,
            cancel_event=cancel_event,
        )

        audio_meta = None
        tr_out = None
        audio_status = "NO_AUDIO"
        audio_warnings: list[str] = []
        if metadata.has_audio and model_manager is not None:
            audio_meta, tr_out, audio_status, audio_warnings = self._audio.process_video_audio(
                file_path=file_path,
                metadata=metadata,
                model_manager=model_manager,
                requested_language=requested_language,
                cancel_event=cancel_event,
            )
        elif metadata.has_audio and model_manager is None:
            audio_status = "FAILED"
            audio_warnings.append("ModelManager not provided; skipped optional video audio ASR.")

        # Reconcile authoritative duration & completeness across both streams cleanly
        eff_duration = max(
            metadata.duration_ms,
            decode_out.observed_duration_ms,
            tr_out.processed_duration_ms if tr_out is not None else 0,
        )
        final_meta = VideoMetadata(
            container_format=metadata.container_format,
            codec=metadata.codec,
            duration_ms=eff_duration,
            duration_source=(
                "decoded_stream"
                if metadata.duration_ms == 0 and eff_duration > 0
                else metadata.duration_source
            ),
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
            rotation_degrees=metadata.rotation_degrees,
            has_audio=metadata.has_audio,
            audio_codec=metadata.audio_codec,
            audio_sample_rate=metadata.audio_sample_rate,
            audio_channels=metadata.audio_channels,
            video_stream_index=metadata.video_stream_index,
            audio_stream_index=metadata.audio_stream_index,
            file_size_bytes=metadata.file_size_bytes,
            media_type=metadata.media_type,
            decoder_backend=metadata.decoder_backend,
            warnings=metadata.warnings,
            timeline_metadata=metadata.timeline_metadata,
        )

        total_corrupt = decode_out.corrupted_packet_count + (
            tr_out.corrupted_packet_count if tr_out is not None else 0
        )
        total_lost_ms = decode_out.estimated_lost_ms + (
            tr_out.estimated_lost_ms if tr_out is not None else 0
        )
        is_partial = (
            total_corrupt > 0
            or (tr_out is not None and tr_out.processing_completeness == "PARTIAL")
            or (metadata.has_audio and audio_status == "FAILED")
            or ocr_out.skipped_by_budget_count > 0
        )
        all_warnings = (
            list(decode_out.warnings) + list(ocr_out.warnings) + list(audio_warnings)
        )
        unique_cnt = sum(1 for f in decode_out.frames if not f.reused_visual_asset)

        merged_gaps = list(decode_out.missing_ranges) + (
            list(tr_out.missing_ranges) if tr_out is not None else []
        )
        merged_disc = list(decode_out.discontinuities) + (
            list(tr_out.timeline_discontinuities) if tr_out is not None else []
        )

        return VideoProcessingResult(
            metadata=final_meta,
            frames=decode_out.frames,
            ocr_results=ocr_out.results,
            audio_metadata=audio_meta,
            transcription_output=tr_out,
            audio_status=audio_status,
            processing_completeness="PARTIAL" if is_partial else "COMPLETE",
            decoded_frame_count=decode_out.decoded_frame_count,
            retained_frame_count=len(decode_out.frames),
            unique_frame_count=unique_cnt,
            ocr_evaluated_count=ocr_out.evaluated_count,
            ocr_reused_count=ocr_out.reused_count,
            corrupted_packet_count=total_corrupt,
            estimated_lost_ms=total_lost_ms,
            missing_ranges=merged_gaps,
            timeline_discontinuities=merged_disc,
            frame_sampling_policy=decode_out.frame_sampling_policy,
            warnings=all_warnings,
            processing_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
