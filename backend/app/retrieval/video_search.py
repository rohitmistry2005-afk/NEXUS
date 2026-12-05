"""Video retrieval service spanning speech transcripts, frame OCR, & CLIP video keyframes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select

from backend.app.audio.contracts import format_timestamp_ms, format_timestamp_range
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingModelUnavailableError,
    RetrievalScopeError,
    ValidationError,
    VideoProcessingDisabledError,
    VisualModelUnavailableError,
)
from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript
from backend.app.database.models.source import Source
from backend.app.database.models.video_asset import VideoAsset, VideoFrame
from backend.app.database.models.visual_asset import VisualAsset
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.video_repository import VideoRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ml.model_download import (
    verify_local_embedding_model,
    verify_local_visual_model,
)
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.result_hydrator import ResultHydrator
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.clip_encoder import ClipEncoder
from backend.app.vision.image_preprocessor import ImagePreprocessor


def _matches_temporal_filter(
    *,
    start_ms: int,
    end_ms: int,
    start_ms_gte: int | None,
    end_ms_lte: int | None,
    mode: Literal["overlap", "contained"],
) -> bool:
    if start_ms_gte is None and end_ms_lte is None:
        return True
    if mode == "contained":
        if start_ms_gte is not None and start_ms < start_ms_gte:
            return False
        return not (end_ms_lte is not None and end_ms > end_ms_lte)
    # overlap
    if start_ms_gte is not None and end_ms < start_ms_gte:
        return False
    return not (end_ms_lte is not None and start_ms > end_ms_lte)


class VideoSearchService:
    """Executes KB-scoped video retrieval over transcript, frame OCR, & CLIP frame indices."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
        clip_encoder: ClipEncoder | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._text_encoder = text_encoder
        self._clip_encoder = clip_encoder
        self._vector_store = vector_store
        self._hydrator = ResultHydrator(settings=settings, db=db)
        self._source_repo = SourceRepository()
        self._video_repo = VideoRepository()
        self._visual_repo = VisualAssetRepository()
        self._img_prep = ImagePreprocessor(settings)

    def _validate_scope(
        self,
        *,
        knowledge_base_id: str | None,
        source_ids: list[str] | None,
        require_kb_scope: bool,
    ) -> set[str] | None:
        if require_kb_scope and (not knowledge_base_id or not knowledge_base_id.strip()):
            raise RetrievalScopeError("Video search requires knowledge_base_id scope.")
        if source_ids:
            clean_ids = [s.strip() for s in source_ids if s and s.strip()]
            with self._db.session_scope() as session:
                rows = self._source_repo.get_by_ids(session, clean_ids)
                row_map = {r.id: r for r in rows}
                missing = [sid for sid in clean_ids if sid not in row_map]
                if missing:
                    raise RetrievalScopeError(
                        "One or more source_ids do not exist.",
                        details={"missing_source_ids": missing},
                    )
                if knowledge_base_id is not None:
                    foreign = [r.id for r in rows if r.knowledge_base_id != knowledge_base_id]
                    if foreign:
                        raise RetrievalScopeError(
                            "source_ids contain sources outside knowledge_base_id.",
                            details={
                                "knowledge_base_id": knowledge_base_id,
                                "foreign_source_ids": foreign,
                            },
                        )
                return set(clean_ids)
        return None

    def _validate_temporal_params(
        self,
        *,
        start_ms_gte: int | None,
        end_ms_lte: int | None,
        temporal_filter_mode: Literal["overlap", "contained"],
    ) -> None:
        if temporal_filter_mode not in ("overlap", "contained"):
            raise ValidationError("temporal_filter_mode must be 'overlap' or 'contained'.")
        if start_ms_gte is not None and end_ms_lte is not None:
            if end_ms_lte <= start_ms_gte:
                raise ValidationError("end_ms_lte must be strictly greater than start_ms_gte.")
            max_span = int(self._settings.max_video_duration_seconds * 1000)
            if (end_ms_lte - start_ms_gte) > max_span:
                raise ValidationError(
                    f"Requested temporal query span exceeds video max duration ({max_span} ms)."
                )

    def search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        video_asset_id: str | None = None,
        modalities: list[str] | None = None,
        language: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        temporal_filter_mode: Literal["overlap", "contained"] = "overlap",
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not self._settings.video_enabled:
            raise VideoProcessingDisabledError(
                "Video search unavailable because NEXUS_VIDEO_ENABLED=false."
            )
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError("Video search query must be non-empty.")

        limit = top_k if top_k is not None else self._settings.video_search_default_top_k
        if limit < 1 or limit > self._settings.video_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.video_search_max_top_k}."
            )

        self._validate_temporal_params(
            start_ms_gte=start_ms_gte,
            end_ms_lte=end_ms_lte,
            temporal_filter_mode=temporal_filter_mode,
        )
        allowed_sources = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )

        requested_mods = {
            m.strip().lower() for m in (modalities or ["transcript", "ocr", "frame"]) if m.strip()
        }
        want_transcript = bool(
            requested_mods & {"transcript", "speech", "video_transcript", "audio"}
        )
        want_ocr = bool(requested_mods & {"ocr", "video_ocr", "text"})
        want_frame = bool(requested_mods & {"frame", "visual", "video_frame", "video_visual"})

        filtered_total = 0
        scanned_total = 0
        transcript_results: list[dict[str, Any]] = []
        ocr_results: list[dict[str, Any]] = []
        frame_results: list[dict[str, Any]] = []

        if (want_transcript or want_ocr) and not verify_local_embedding_model(
            self._settings
        ).verified:
            raise EmbeddingModelUnavailableError(
                "MiniLM embedding model unavailable for video text/transcript search."
            )
        if want_frame and self._clip_encoder is not None and not verify_local_visual_model(
            self._settings
        ).verified:
            raise VisualModelUnavailableError(
                "CLIP model unavailable for video visual frame search."
            )

        with self._db.session_scope() as session:
            va_stmt = select(VideoAsset.id).where(
                VideoAsset.processing_status.notin_(("STALE", "DELETING", "FAILED", "CANCELLED"))
            )
            if knowledge_base_id:
                va_stmt = va_stmt.where(VideoAsset.knowledge_base_id == knowledge_base_id)
            if allowed_sources is not None:
                va_stmt = va_stmt.where(VideoAsset.source_id.in_(allowed_sources))
            if video_asset_id:
                va_stmt = va_stmt.where(VideoAsset.id == video_asset_id)
            has_active_video = session.scalar(va_stmt.limit(1)) is not None

        q_vec_text: list[float] | None = None
        if has_active_video and (want_transcript or want_ocr):
            q_vec_text = self._text_encoder.encode_query(cleaned)

        if has_active_video and want_transcript and q_vec_text is not None:
            t_res, t_scan, t_filt = self._search_text_modality(
                query_vector=q_vec_text,
                record_type="video_transcript",
                limit=limit,
                knowledge_base_id=knowledge_base_id,
                allowed_source_ids=allowed_sources,
                video_asset_id=video_asset_id,
                language=language,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                temporal_filter_mode=temporal_filter_mode,
                min_score=min_score,
            )
            transcript_results = t_res
            scanned_total += t_scan
            filtered_total += t_filt

        if want_ocr and q_vec_text is not None:
            o_res, o_scan, o_filt = self._search_text_modality(
                query_vector=q_vec_text,
                record_type="video_ocr",
                limit=limit,
                knowledge_base_id=knowledge_base_id,
                allowed_source_ids=allowed_sources,
                video_asset_id=video_asset_id,
                language=None,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                temporal_filter_mode=temporal_filter_mode,
                min_score=min_score,
            )
            ocr_results = o_res
            scanned_total += o_scan
            filtered_total += o_filt

        if has_active_video and want_frame and self._clip_encoder is not None:
            q_vec_vis = self._clip_encoder.encode_text_query(cleaned)
            f_res, f_scan, f_filt = self._search_visual_frames(
                query_vector=q_vec_vis,
                limit=limit,
                knowledge_base_id=knowledge_base_id,
                allowed_source_ids=allowed_sources,
                video_asset_id=video_asset_id,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                temporal_filter_mode=temporal_filter_mode,
                min_score=min_score,
            )
            frame_results = f_res
            scanned_total += f_scan
            filtered_total += f_filt

        combined = transcript_results + ocr_results + frame_results
        combined.sort(key=lambda r: (-float(r["score"]), int(r.get("timestamp_ms") or 0)))
        for idx, item in enumerate(combined[:limit], start=1):
            item["rank"] = idx

        return {
            "query": cleaned,
            "knowledge_base_id": knowledge_base_id,
            "top_k": limit,
            "total_results": min(limit, len(combined)),
            "transcript_results": transcript_results[:limit],
            "ocr_results": ocr_results[:limit],
            "frame_results": frame_results[:limit],
            "results": combined[:limit],
            "scanned_candidates": scanned_total,
            "filtered_stale_or_orphaned": filtered_total,
            "search_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    def search_frames_by_image(
        self,
        *,
        image_path: Path,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        video_asset_id: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        temporal_filter_mode: Literal["overlap", "contained"] = "overlap",
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not self._settings.video_enabled:
            raise VideoProcessingDisabledError("Video search disabled.")
        if self._clip_encoder is None or not verify_local_visual_model(self._settings).verified:
            raise VisualModelUnavailableError("CLIP visual encoder unavailable for image-to-frame.")

        limit = top_k if top_k is not None else self._settings.video_search_default_top_k
        self._validate_temporal_params(
            start_ms_gte=start_ms_gte,
            end_ms_lte=end_ms_lte,
            temporal_filter_mode=temporal_filter_mode,
        )
        allowed_sources = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )
        from PIL import Image

        with Image.open(image_path) as raw_img:
            q_vec_vis = self._clip_encoder.encode_query_image(raw_img.convert("RGB"))
        f_res, f_scan, f_filt = self._search_visual_frames(
            query_vector=q_vec_vis,
            limit=limit,
            knowledge_base_id=knowledge_base_id,
            allowed_source_ids=allowed_sources,
            video_asset_id=video_asset_id,
            start_ms_gte=start_ms_gte,
            end_ms_lte=end_ms_lte,
            temporal_filter_mode=temporal_filter_mode,
            min_score=min_score,
        )
        for idx, item in enumerate(f_res, start=1):
            item["rank"] = idx
        return {
            "query_mode": "image_to_frame",
            "knowledge_base_id": knowledge_base_id,
            "top_k": limit,
            "total_results": len(f_res),
            "frame_results": f_res,
            "results": f_res,
            "scanned_candidates": f_scan,
            "filtered_stale_or_orphaned": f_filt,
            "search_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    def _search_text_modality(
        self,
        *,
        query_vector: list[float],
        record_type: Literal["video_transcript", "video_ocr"],
        limit: int,
        knowledge_base_id: str | None,
        allowed_source_ids: set[str] | None,
        video_asset_id: str | None,
        language: str | None,
        start_ms_gte: int | None,
        end_ms_lte: int | None,
        temporal_filter_mode: Literal["overlap", "contained"],
        min_score: float | None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        max_scan = max(limit * 4, self._settings.retrieval_max_scan_candidates)
        page_size = min(max_scan, max(limit * 4, 25))
        offset = 0
        scanned = 0
        filtered = 0
        seen_pts: set[str] = set()
        seen_chunks: set[str] = set()
        results: list[dict[str, Any]] = []
        norm_lang = language.strip().lower() if language else None

        while scanned < max_scan:
            cur_lim = min(page_size, max_scan - scanned)
            raw_hits = self._vector_store.search(
                query_vector,
                limit=cur_lim,
                offset=offset,
                knowledge_base_id=knowledge_base_id,
                source_ids=list(allowed_source_ids) if allowed_source_ids else None,
                min_score=min_score,
                record_type=record_type,
            )
            if not raw_hits:
                break
            scanned += len(raw_hits)
            offset += len(raw_hits)
            dedup_hits = [h for h in raw_hits if h.point_id not in seen_pts]
            for h in dedup_hits:
                seen_pts.add(h.point_id)

            hydrated = self._hydrator.hydrate_batch(
                dedup_hits,
                collection_name=self._vector_store.collection_name,
                required_kb_id=knowledge_base_id,
                allowed_source_ids=allowed_source_ids,
            )
            filtered += hydrated.filtered_count
            if not hydrated.candidates:
                if len(raw_hits) < cur_lim:
                    break
                continue

            with self._db.session_scope() as session:
                for cand in hydrated.candidates:
                    cid = str(cand["chunk_id"])
                    if cid in seen_chunks:
                        continue
                    pl = dict(cand.get("metadata") or cand.get("qdrant_payload") or {})
                    va_id = cand.get("video_asset_id") or pl.get("video_asset_id")
                    if not va_id:
                        filtered += 1
                        continue
                    va_id = str(va_id)
                    if video_asset_id and va_id != video_asset_id:
                        continue

                    v_asset = session.get(VideoAsset, va_id)
                    if (
                        v_asset is None
                        or v_asset.processing_status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                        or int(v_asset.content_generation) != int(cand["content_generation"])
                    ):
                        filtered += 1
                        continue

                    if record_type == "video_transcript":
                        aa_id = cand.get("audio_asset_id") or pl.get("audio_asset_id")
                        tr_id = cand.get("audio_transcript_id") or pl.get("audio_transcript_id")
                        if not aa_id or not tr_id:
                            filtered += 1
                            continue
                        a_asset = session.get(AudioAsset, str(aa_id))
                        a_tr = session.get(AudioTranscript, str(tr_id))
                        if (
                            a_asset is None
                            or a_tr is None
                            or a_asset.processing_status in ("STALE", "DELETING", "FAILED")
                            or a_tr.status in ("STALE", "DELETING", "FAILED")
                            or int(a_asset.content_generation) != int(cand["content_generation"])
                        ):
                            filtered += 1
                            continue
                        seg_rows = list(
                            session.scalars(
                                select(AudioSegment)
                                .where(AudioSegment.transcript_id == a_tr.id)
                                .order_by(AudioSegment.segment_index.asc())
                            ).all()
                        )
                        s_ms = int(pl.get("audio_start_ms") or pl.get("video_timestamp_ms") or 0)
                        e_ms = int(pl.get("audio_end_ms") or s_ms)
                        ov_segs = [s for s in seg_rows if s.end_ms >= s_ms and s.start_ms <= e_ms]
                        if ov_segs:
                            s_ms = min(s.start_ms for s in ov_segs)
                            e_ms = max(s.end_ms for s in ov_segs)
                            lang_val = ov_segs[0].language or a_tr.detected_language
                        else:
                            lang_val = a_tr.detected_language
                        if norm_lang and (not lang_val or lang_val.lower() != norm_lang):
                            continue
                        if not _matches_temporal_filter(
                            start_ms=s_ms,
                            end_ms=e_ms,
                            start_ms_gte=start_ms_gte,
                            end_ms_lte=end_ms_lte,
                            mode=temporal_filter_mode,
                        ):
                            continue
                        seen_chunks.add(cid)
                        enriched = dict(cand)
                        enriched.update(
                            {
                                "modality": "video_transcript",
                                "video_asset_id": v_asset.id,
                                "video_timestamp_ms": s_ms,
                                "start_ms": s_ms,
                                "end_ms": e_ms,
                                "timestamp_ms": s_ms,
                                "display_range": format_timestamp_range(s_ms, e_ms),
                                "display_timestamp": format_timestamp_ms(s_ms),
                                "audio_asset_id": a_asset.id,
                                "audio_transcript_id": a_tr.id,
                                "audio_segment_ids": [s.id for s in ov_segs],
                                "language": lang_val,
                                "processing_completeness": v_asset.processing_completeness,
                                "timing_provenance": v_asset.timing_provenance,
                                "model_id": a_tr.model_id,
                                "model_revision": a_tr.model_revision,
                            }
                        )
                        results.append(enriched)
                    else:
                        vf_id = cand.get("video_frame_id") or pl.get("video_frame_id")
                        v_frame = session.get(VideoFrame, str(vf_id)) if vf_id else None
                        if (
                            v_frame is None
                            or v_frame.processing_status in ("STALE", "DELETING", "FAILED")
                            or int(v_frame.content_generation) != int(cand["content_generation"])
                        ):
                            filtered += 1
                            continue
                        ts_ms = int(v_frame.timestamp_ms)
                        e_ms = ts_ms + int(v_frame.duration_hint_ms or 1000)
                        if not _matches_temporal_filter(
                            start_ms=ts_ms,
                            end_ms=e_ms,
                            start_ms_gte=start_ms_gte,
                            end_ms_lte=end_ms_lte,
                            mode=temporal_filter_mode,
                        ):
                            continue
                        seen_chunks.add(cid)
                        enriched = dict(cand)
                        enriched.update(
                            {
                                "modality": "video_ocr",
                                "video_asset_id": v_asset.id,
                                "video_frame_id": v_frame.id,
                                "frame_index": v_frame.frame_index,
                                "visual_asset_id": v_frame.visual_asset_id,
                                "video_timestamp_ms": ts_ms,
                                "timestamp_ms": ts_ms,
                                "start_ms": ts_ms,
                                "end_ms": e_ms,
                                "display_timestamp": format_timestamp_ms(ts_ms),
                                "display_range": format_timestamp_range(ts_ms, e_ms),
                                "processing_completeness": v_asset.processing_completeness,
                                "timing_provenance": v_frame.timing_provenance,
                                "derivative_storage_reference": (
                                    v_frame.derivative_storage_reference
                                ),
                                "thumbnail_storage_reference": (
                                    v_frame.thumbnail_storage_reference
                                ),
                            }
                        )
                        results.append(enriched)

            if len(results) >= limit or len(raw_hits) < cur_lim:
                break

        results.sort(key=lambda r: (-float(r["score"]), int(r.get("timestamp_ms") or 0)))
        return results[:limit], scanned, filtered

    def _search_visual_frames(
        self,
        *,
        query_vector: list[float],
        limit: int,
        knowledge_base_id: str | None,
        allowed_source_ids: set[str] | None,
        video_asset_id: str | None,
        start_ms_gte: int | None,
        end_ms_lte: int | None,
        temporal_filter_mode: Literal["overlap", "contained"],
        min_score: float | None,
    ) -> tuple[list[dict[str, Any]], int, int]:
        vis_col = self._settings.qdrant_visual_collection_name
        max_scan = max(limit * 4, self._settings.retrieval_max_scan_candidates)
        cur_lim = min(max_scan, max(limit * 4, 25))
        raw_hits = self._vector_store.search(
            query_vector,
            limit=cur_lim,
            offset=0,
            knowledge_base_id=knowledge_base_id,
            source_ids=list(allowed_source_ids) if allowed_source_ids else None,
            asset_types=["VIDEO_KEYFRAME"],
            min_score=min_score,
            collection_name=vis_col,
        )
        filtered = 0
        results: list[dict[str, Any]] = []
        seen_vframes: set[str] = set()

        with self._db.session_scope() as session:
            for hit in raw_hits:
                ref = self._visual_repo.get_published_ref_for_point(
                    session, qdrant_point_id=hit.point_id, collection_name=vis_col
                )
                if ref is None:
                    filtered += 1
                    continue
                if knowledge_base_id and ref.knowledge_base_id != knowledge_base_id:
                    filtered += 1
                    continue
                if allowed_source_ids is not None and ref.source_id not in allowed_source_ids:
                    filtered += 1
                    continue
                asset = session.get(VisualAsset, ref.visual_asset_id)
                source = session.get(Source, ref.source_id)
                if (
                    asset is None
                    or source is None
                    or source.status in (SourceStatus.DELETING.value, "FAILED", "CANCELLED")
                    or asset.processing_status in ("STALE", "DELETING")
                    or int(asset.content_generation) != int(source.content_generation)
                    or int(ref.visual_index_generation) != int(source.content_generation)
                    or not asset.video_asset_id
                ):
                    filtered += 1
                    continue
                if video_asset_id and str(asset.video_asset_id) != video_asset_id:
                    continue
                v_asset = session.get(VideoAsset, str(asset.video_asset_id))
                if (
                    v_asset is None
                    or v_asset.processing_status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or int(v_asset.content_generation) != int(source.content_generation)
                ):
                    filtered += 1
                    continue
                try:
                    self._img_prep.verify_managed_derivative(
                        asset.derivative_storage_reference,
                        expected_sha256=getattr(asset, "derivative_sha256", None),
                        expected_byte_size=getattr(asset, "derivative_byte_size", None),
                    )
                except Exception:
                    filtered += 1
                    continue

                # Select best matching VideoFrame occurrences (handles duplicates cleanly)
                occ_frames = list(
                    session.scalars(
                        select(VideoFrame)
                        .where(
                            VideoFrame.visual_asset_id == asset.id,
                            VideoFrame.video_asset_id == v_asset.id,
                            VideoFrame.processing_status.notin_(("STALE", "DELETING", "FAILED")),
                        )
                        .order_by(VideoFrame.timestamp_ms.asc())
                    ).all()
                )
                if not occ_frames:
                    filtered += 1
                    continue

                matched_frame = None
                for vf in occ_frames:
                    s_ms = int(vf.timestamp_ms)
                    e_ms = s_ms + int(vf.duration_hint_ms or 1000)
                    if _matches_temporal_filter(
                        start_ms=s_ms,
                        end_ms=e_ms,
                        start_ms_gte=start_ms_gte,
                        end_ms_lte=end_ms_lte,
                        mode=temporal_filter_mode,
                    ):
                        matched_frame = vf
                        break
                if matched_frame is None or matched_frame.id in seen_vframes:
                    continue
                seen_vframes.add(matched_frame.id)

                s_ms = int(matched_frame.timestamp_ms)
                e_ms = s_ms + int(matched_frame.duration_hint_ms or 1000)
                results.append(
                    {
                        "modality": "video_frame",
                        "score": round(float(hit.score), 6),
                        "knowledge_base_id": v_asset.knowledge_base_id,
                        "source_id": v_asset.source_id,
                        "source_filename": source.original_filename,
                        "content_generation": v_asset.content_generation,
                        "visual_index_generation": ref.visual_index_generation,
                        "video_asset_id": v_asset.id,
                        "video_frame_id": matched_frame.id,
                        "frame_index": matched_frame.frame_index,
                        "visual_asset_id": asset.id,
                        "asset_type": asset.asset_type,
                        "media_type": asset.media_type,
                        "width": matched_frame.width,
                        "height": matched_frame.height,
                        "image_hash": matched_frame.image_hash,
                        "derivative_storage_reference": matched_frame.derivative_storage_reference,
                        "thumbnail_storage_reference": matched_frame.thumbnail_storage_reference,
                        "video_timestamp_ms": s_ms,
                        "timestamp_ms": s_ms,
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "display_timestamp": format_timestamp_ms(s_ms),
                        "display_range": format_timestamp_range(s_ms, e_ms),
                        "extraction_reason": matched_frame.extraction_reason,
                        "ocr_text_preview": matched_frame.ocr_text_preview,
                        "timing_provenance": matched_frame.timing_provenance,
                        "processing_completeness": v_asset.processing_completeness,
                        "occurrence_timestamps_ms": [int(f.timestamp_ms) for f in occ_frames],
                        "model_revision": ref.model_version,
                    }
                )

        results.sort(key=lambda r: (-float(r["score"]), int(r.get("timestamp_ms") or 0)))
        return results[:limit], len(raw_hits), filtered
