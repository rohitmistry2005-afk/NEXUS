"""Shared-timeline evidence alignment linking video speech, OCR, & sampled frames."""

from __future__ import annotations

from typing import Any

from backend.app.audio.contracts import format_timestamp_ms, format_timestamp_range
from backend.app.core.config import Settings
from backend.app.database.models.source import Source
from backend.app.database.models.video_asset import VideoAsset
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.repositories.video_repository import VideoRepository
from backend.app.database.session import DatabaseManager
from backend.app.vision.image_preprocessor import ImagePreprocessor


class TemporalEvidenceCoordinator:
    """Aligns speech, screen OCR, and visual keyframes within a bounded temporal window."""

    def __init__(self, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self._video_repo = VideoRepository()
        self._img_prep = ImagePreprocessor(settings)

    def coordinate(
        self,
        *,
        speech_candidates: list[dict[str, Any]],
        ocr_candidates: list[dict[str, Any]],
        frame_candidates: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Pull nearby keyframes around strong speech/OCR hits & link cross-modal anchors."""
        win_ms = int(self._settings.video_temporal_association_window_ms)
        max_speech = int(self._settings.video_rag_max_speech_evidence)
        max_ocr = int(self._settings.video_rag_max_ocr_evidence)
        max_frames = int(self._settings.video_rag_max_frame_evidence)

        sel_speech = list(speech_candidates)[:max_speech]
        sel_ocr = list(ocr_candidates)[:max_ocr]
        sel_frames = list(frame_candidates)
        seen_visual_ids: set[str] = {
            str(f["visual_asset_id"]) for f in sel_frames if f.get("visual_asset_id")
        }
        seen_frame_ids: set[str] = {
            str(f["video_frame_id"]) for f in sel_frames if f.get("video_frame_id")
        }

        # Pull temporally aligned keyframes near speech or OCR anchors when slots remain
        if len(sel_frames) < max_frames and (sel_speech or sel_ocr):
            anchors: list[tuple[str, int, float]] = []
            for s in sel_speech:
                anchors.append(
                    (
                        str(s["video_asset_id"]),
                        int(s.get("timestamp_ms") or s.get("start_ms") or 0),
                        float(s.get("score") or 0.5),
                    )
                )
            for o in sel_ocr:
                anchors.append(
                    (
                        str(o["video_asset_id"]),
                        int(o.get("timestamp_ms") or 0),
                        float(o.get("score") or 0.5),
                    )
                )

            with self._db.session_scope() as session:
                for va_id, anchor_ms, anchor_score in anchors:
                    if len(sel_frames) >= max_frames:
                        break
                    v_asset = session.get(VideoAsset, va_id)
                    if v_asset is None or v_asset.processing_status in (
                        "STALE",
                        "DELETING",
                        "FAILED",
                    ):
                        continue
                    src = session.get(Source, v_asset.source_id)
                    if src is None or src.status in ("DELETING", "FAILED", "CANCELLED"):
                        continue
                    near_frames = self._video_repo.list_frames_near_timestamp(
                        session,
                        va_id,
                        timestamp_ms=anchor_ms,
                        window_ms=win_ms,
                        limit=3,
                    )
                    for nf in near_frames:
                        if len(sel_frames) >= max_frames:
                            break
                        if nf.id in seen_frame_ids or (
                            nf.visual_asset_id and nf.visual_asset_id in seen_visual_ids
                        ):
                            continue
                        vis = (
                            session.get(VisualAsset, nf.visual_asset_id)
                            if nf.visual_asset_id
                            else None
                        )
                        if vis is None or vis.processing_status in ("STALE", "DELETING"):
                            continue
                        try:
                            self._img_prep.verify_managed_derivative(
                                nf.derivative_storage_reference,
                                expected_sha256=nf.derivative_sha256,
                                expected_byte_size=nf.derivative_byte_size,
                            )
                        except Exception:
                            continue
                        seen_frame_ids.add(nf.id)
                        if nf.visual_asset_id:
                            seen_visual_ids.add(nf.visual_asset_id)
                        s_ms = int(nf.timestamp_ms)
                        e_ms = s_ms + int(nf.duration_hint_ms or 1000)
                        sel_frames.append(
                            {
                                "modality": "video_frame",
                                "score": round(anchor_score * 0.9, 6),
                                "knowledge_base_id": v_asset.knowledge_base_id,
                                "source_id": v_asset.source_id,
                                "source_filename": src.original_filename,
                                "content_generation": v_asset.content_generation,
                                "visual_index_generation": v_asset.content_generation,
                                "video_asset_id": v_asset.id,
                                "video_frame_id": nf.id,
                                "frame_index": nf.frame_index,
                                "visual_asset_id": vis.id,
                                "asset_type": vis.asset_type,
                                "media_type": vis.media_type,
                                "width": nf.width,
                                "height": nf.height,
                                "image_hash": nf.image_hash,
                                "derivative_storage_reference": nf.derivative_storage_reference,
                                "thumbnail_storage_reference": nf.thumbnail_storage_reference,
                                "video_timestamp_ms": s_ms,
                                "timestamp_ms": s_ms,
                                "start_ms": s_ms,
                                "end_ms": e_ms,
                                "display_timestamp": format_timestamp_ms(s_ms),
                                "display_range": format_timestamp_range(s_ms, e_ms),
                                "extraction_reason": f"temporal_near_{anchor_ms}ms",
                                "ocr_text_preview": nf.ocr_text_preview,
                                "timing_provenance": nf.timing_provenance,
                                "processing_completeness": v_asset.processing_completeness,
                                "model_revision": self._settings.clip_model_version,
                            }
                        )

        sel_frames = sel_frames[:max_frames]

        # Annotate cross-modal temporal associations without mutating provenance
        for s in sel_speech:
            s_start = int(s.get("start_ms") or s.get("timestamp_ms") or 0)
            s_end = int(s.get("end_ms") or s_start)
            va_id = str(s["video_asset_id"])
            near_f_ids = [
                f["video_frame_id"]
                for f in sel_frames
                if str(f["video_asset_id"]) == va_id
                and (int(f["timestamp_ms"]) >= s_start - win_ms)
                and (int(f["timestamp_ms"]) <= s_end + win_ms)
            ]
            s["associated_frame_ids"] = near_f_ids

        for f in sel_frames:
            f_ts = int(f.get("timestamp_ms") or 0)
            va_id = str(f["video_asset_id"])
            near_s_ranges = [
                s.get("display_range")
                for s in sel_speech
                if str(s["video_asset_id"]) == va_id
                and int(s.get("end_ms") or 0) >= f_ts - win_ms
                and int(s.get("start_ms") or 0) <= f_ts + win_ms
            ]
            f["associated_speech_ranges"] = near_s_ranges

        return sel_speech, sel_ocr, sel_frames
