"""Bounded OCR extraction across sampled & deduplicated Phase 9 video frames."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import GenerationCancelledError
from backend.app.video.contracts import SampledVideoFrameDraft, VideoFrameOcrDraft
from backend.app.vision.image_preprocessor import ImagePreprocessor
from backend.app.vision.ocr_engine import TesseractOcrEngine


@dataclass(frozen=True)
class VideoOcrBatchOutcome:
    results: list[VideoFrameOcrDraft]
    evaluated_count: int
    reused_count: int
    skipped_by_budget_count: int
    warnings: list[str]


class VideoOcrProcessor:
    """Runs bounded Tesseract OCR across unique keyframe derivatives, reusing static duplicates."""

    def __init__(
        self,
        settings: Settings,
        *,
        ocr_engine: TesseractOcrEngine | None = None,
    ) -> None:
        self._settings = settings
        self._ocr = ocr_engine or TesseractOcrEngine(settings)
        self._img_prep = ImagePreprocessor(settings)

    def extract_frames_ocr(
        self,
        frames: list[SampledVideoFrameDraft],
        *,
        cancel_event: threading.Event | None = None,
    ) -> VideoOcrBatchOutcome:
        warnings: list[str] = []
        if not frames:
            return VideoOcrBatchOutcome(
                results=[],
                evaluated_count=0,
                reused_count=0,
                skipped_by_budget_count=0,
                warnings=[],
            )

        max_ocr = int(self._settings.video_max_ocr_frames)
        if max_ocr <= 0 or not self._settings.ocr_enabled:
            return VideoOcrBatchOutcome(
                results=[],
                evaluated_count=0,
                reused_count=0,
                skipped_by_budget_count=len(frames),
                warnings=["Video frame OCR disabled or zero OCR frame budget configured."],
            )

        avail = self._ocr.get_availability()
        if not avail.get("available"):
            warnings.append(
                f"Tesseract OCR unavailable ({avail.get('reason') or avail.get('status')}); "
                "continuing video ingestion without on-frame OCR."
            )
            return VideoOcrBatchOutcome(
                results=[],
                evaluated_count=0,
                reused_count=0,
                skipped_by_budget_count=len(frames),
                warnings=warnings,
            )

        unique_frames = [f for f in frames if not f.reused_visual_asset]
        if len(unique_frames) <= max_ocr:
            selected_unique_indices = {f.frame_index for f in unique_frames}
            skipped_budget = 0
        else:
            pick_pos = np.linspace(0, len(unique_frames) - 1, max_ocr, dtype=int)
            selected_unique_indices = {unique_frames[int(pos)].frame_index for pos in pick_pos}
            skipped_budget = len(unique_frames) - len(selected_unique_indices)
            warnings.append(
                f"Sampled {len(selected_unique_indices)} of {len(unique_frames)} unique keyframes "
                f"for bounded video OCR (budget={max_ocr})."
            )

        ocr_by_frame_idx: dict[int, VideoFrameOcrDraft] = {}
        ocr_by_deriv_sha: dict[str, VideoFrameOcrDraft] = {}
        results: list[VideoFrameOcrDraft] = []
        evaluated = 0
        reused = 0

        for fr in frames:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelledError("Video frame OCR cancelled.")

            # Reuse prior OCR for visually identical/duplicate frames cleanly
            prior = ocr_by_deriv_sha.get(fr.derivative_sha256)
            if prior is None and fr.is_duplicate_of_frame_index is not None:
                prior = ocr_by_frame_idx.get(fr.is_duplicate_of_frame_index)

            if prior is not None:
                reused_draft = VideoFrameOcrDraft(
                    frame_index=fr.frame_index,
                    timestamp_ms=fr.timestamp_ms,
                    text=prior.text,
                    raw_text=prior.raw_text,
                    word_count=prior.word_count,
                    line_count=prior.line_count,
                    mean_confidence=prior.mean_confidence,
                    bounding_boxes=list(prior.bounding_boxes),
                    is_empty=prior.is_empty,
                    warnings=[],
                    reused_from_frame_index=prior.frame_index,
                )
                results.append(reused_draft)
                reused += 1
                continue

            if fr.frame_index not in selected_unique_indices:
                continue

            try:
                deriv_path = self._img_prep.verify_managed_derivative(
                    fr.derivative_storage_reference,
                    expected_sha256=fr.derivative_sha256,
                    expected_byte_size=fr.derivative_byte_size,
                )
                with Image.open(deriv_path) as im:
                    rgb = im.convert("RGB")
                ocr_out = self._ocr.extract(
                    rgb,
                    strategy="auto",
                    cancel_event=cancel_event,
                )
                cleaned = "\n".join(
                    ln.strip() for ln in (ocr_out.extracted_text or "").splitlines() if ln.strip()
                )
                words = cleaned.split() if cleaned else []
                lines = cleaned.splitlines() if cleaned else []
                draft = VideoFrameOcrDraft(
                    frame_index=fr.frame_index,
                    timestamp_ms=fr.timestamp_ms,
                    text=cleaned,
                    raw_text=ocr_out.extracted_text or "",
                    word_count=len(words),
                    line_count=len(lines),
                    mean_confidence=ocr_out.mean_confidence,
                    bounding_boxes=list(ocr_out.word_boxes),
                    is_empty=(len(words) == 0),
                    warnings=list(ocr_out.warnings),
                    reused_from_frame_index=None,
                )
                evaluated += 1
                ocr_by_frame_idx[fr.frame_index] = draft
                ocr_by_deriv_sha[fr.derivative_sha256] = draft
                results.append(draft)
            except GenerationCancelledError:
                raise
            except Exception as exc:
                warnings.append(f"Frame {fr.frame_index} ({fr.timestamp_ms}ms) OCR error: {exc}")

        return VideoOcrBatchOutcome(
            results=results,
            evaluated_count=evaluated,
            reused_count=reused,
            skipped_by_budget_count=skipped_budget,
            warnings=warnings,
        )
