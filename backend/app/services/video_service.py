"""Application service for inspecting Phase 9 VideoAssets and sampled VideoFrames."""

from __future__ import annotations

from typing import Any

from backend.app.audio.contracts import format_timestamp_ms
from backend.app.core.config import Settings
from backend.app.core.exceptions import EntityNotFoundError, VideoAssetNotFoundError
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.video_repository import VideoRepository
from backend.app.database.session import DatabaseManager


class VideoService:
    """Provides inspection & status queries for ingested video assets & timestamped frames."""

    def __init__(self, *, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self._source_repo = SourceRepository()
        self._video_repo = VideoRepository()

    @staticmethod
    def serialize_asset(asset: Any) -> dict[str, Any]:
        return {
            "id": asset.id,
            "knowledge_base_id": asset.knowledge_base_id,
            "source_id": asset.source_id,
            "content_generation": asset.content_generation,
            "media_type": asset.media_type,
            "container_format": asset.container_format,
            "codec": asset.codec,
            "duration_ms": asset.duration_ms,
            "width": asset.width,
            "height": asset.height,
            "fps": asset.fps,
            "rotation_degrees": asset.rotation_degrees,
            "has_audio": asset.has_audio,
            "audio_codec": asset.audio_codec,
            "audio_sample_rate": asset.audio_sample_rate,
            "audio_channels": asset.audio_channels,
            "stream_start_ms": asset.stream_start_ms,
            "container_origin_ms": asset.container_origin_ms,
            "timing_provenance": asset.timing_provenance,
            "processing_status": asset.processing_status,
            "processing_completeness": asset.processing_completeness,
            "decoded_frame_count": asset.decoded_frame_count,
            "retained_frame_count": asset.retained_frame_count,
            "unique_frame_count": asset.unique_frame_count,
            "ocr_evaluated_count": asset.ocr_evaluated_count,
            "corrupted_packet_count": asset.corrupted_packet_count,
            "estimated_lost_ms": asset.estimated_lost_ms,
            "frame_sampling_policy": dict(asset.frame_sampling_policy_json or {}),
            "warnings": list(asset.warnings_json or []),
            "created_at": asset.created_at,
            "updated_at": asset.updated_at,
        }

    @staticmethod
    def serialize_frame(vf: Any) -> dict[str, Any]:
        return {
            "id": vf.id,
            "video_asset_id": vf.video_asset_id,
            "frame_index": vf.frame_index,
            "timestamp_ms": vf.timestamp_ms,
            "display_timestamp": format_timestamp_ms(vf.timestamp_ms),
            "duration_hint_ms": vf.duration_hint_ms,
            "timing_provenance": vf.timing_provenance,
            "extraction_reason": vf.extraction_reason,
            "scene_score": vf.scene_score,
            "visual_asset_id": vf.visual_asset_id,
            "is_duplicate": vf.is_duplicate,
            "duplicate_of_frame_index": vf.duplicate_of_frame_index,
            "width": vf.width,
            "height": vf.height,
            "derivative_storage_reference": vf.derivative_storage_reference,
            "thumbnail_storage_reference": vf.thumbnail_storage_reference,
            "ocr_text_preview": vf.ocr_text_preview,
            "ocr_word_count": vf.ocr_word_count,
            "ocr_status": vf.ocr_status,
            "processing_status": vf.processing_status,
        }

    def get_source_video(self, source_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            assets = self._video_repo.list_assets_for_source(session, source_id, active_only=True)
            if not assets:
                raise VideoAssetNotFoundError(
                    f"No active VideoAsset found for source '{source_id}'."
                )
            return self.serialize_asset(assets[0])

    def list_source_frames(
        self,
        source_id: str,
        *,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            assets = self._video_repo.list_assets_for_source(session, source_id, active_only=True)
            if not assets:
                raise VideoAssetNotFoundError(
                    f"No active VideoAsset found for source '{source_id}'."
                )
            frames = self._video_repo.list_frames_for_video(session, assets[0].id, limit=500)
            sliced = frames[offset : offset + limit]
            return [self.serialize_frame(f) for f in sliced], len(frames)

    def list_asset_frames(
        self,
        video_asset_id: str,
        *,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            asset = self._video_repo.get_asset(session, video_asset_id)
            if asset is None or asset.processing_status in ("STALE", "DELETING"):
                raise VideoAssetNotFoundError(f"VideoAsset '{video_asset_id}' not found.")
            frames = self._video_repo.list_frames_for_video(session, asset.id, limit=500)
            if start_ms_gte is not None:
                frames = [f for f in frames if f.timestamp_ms >= start_ms_gte]
            if end_ms_lte is not None:
                frames = [f for f in frames if f.timestamp_ms <= end_ms_lte]
            sliced = frames[offset : offset + limit]
            return [self.serialize_frame(f) for f in sliced], len(frames)

    def get_asset_status(self, video_asset_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            asset = self._video_repo.get_asset(session, video_asset_id)
            if asset is None or asset.processing_status in ("STALE", "DELETING"):
                raise VideoAssetNotFoundError(f"VideoAsset '{video_asset_id}' not found.")
            cov = dict(asset.coverage_metadata_json or {})
            return {
                "video_asset_id": asset.id,
                "source_id": asset.source_id,
                "content_generation": asset.content_generation,
                "processing_status": asset.processing_status,
                "processing_completeness": asset.processing_completeness,
                "duration_ms": asset.duration_ms,
                "retained_frame_count": asset.retained_frame_count,
                "unique_frame_count": asset.unique_frame_count,
                "ocr_evaluated_count": asset.ocr_evaluated_count,
                "audio_status": cov.get("audio_status"),
                "corrupted_packet_count": asset.corrupted_packet_count,
                "estimated_lost_ms": asset.estimated_lost_ms,
                "warnings": list(asset.warnings_json or []),
            }
