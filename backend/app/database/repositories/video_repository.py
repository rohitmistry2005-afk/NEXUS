"""Repository for Phase 9 VideoAsset & VideoFrame CRUD, temporal queries, & stale cleanup."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.video_asset import VideoAsset, VideoFrame


class VideoRepository:
    """Encapsulates persistence and lifecycle operations for VideoAsset and VideoFrame."""

    def get_asset(self, session: Session, video_asset_id: str) -> VideoAsset | None:
        return session.get(VideoAsset, video_asset_id)

    def get_frame(self, session: Session, video_frame_id: str) -> VideoFrame | None:
        return session.get(VideoFrame, video_frame_id)

    def list_assets_for_source(
        self,
        session: Session,
        source_id: str,
        *,
        active_only: bool = True,
    ) -> list[VideoAsset]:
        stmt = select(VideoAsset).where(VideoAsset.source_id == source_id)
        if active_only:
            stmt = stmt.where(VideoAsset.processing_status.notin_(("STALE", "DELETING")))
        stmt = stmt.order_by(VideoAsset.created_at.desc())
        return list(session.scalars(stmt).all())

    def list_frames_for_video(
        self,
        session: Session,
        video_asset_id: str,
        *,
        limit: int = 200,
    ) -> list[VideoFrame]:
        stmt = (
            select(VideoFrame)
            .where(VideoFrame.video_asset_id == video_asset_id)
            .order_by(VideoFrame.timestamp_ms.asc(), VideoFrame.frame_index.asc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def list_frames_near_timestamp(
        self,
        session: Session,
        video_asset_id: str,
        *,
        timestamp_ms: int,
        window_ms: int = 5000,
        limit: int = 10,
    ) -> list[VideoFrame]:
        lo = max(0, int(timestamp_ms) - int(window_ms))
        hi = int(timestamp_ms) + int(window_ms)
        stmt = (
            select(VideoFrame)
            .where(
                VideoFrame.video_asset_id == video_asset_id,
                VideoFrame.processing_status.notin_(("STALE", "DELETING", "FAILED")),
                VideoFrame.timestamp_ms >= lo,
                VideoFrame.timestamp_ms <= hi,
            )
            .order_by(func.abs(VideoFrame.timestamp_ms - int(timestamp_ms)).asc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def mark_prior_generations_stale(
        self,
        session: Session,
        *,
        source_id: str,
        keep_generation: int,
    ) -> int:
        assets = list(
            session.scalars(
                select(VideoAsset).where(
                    VideoAsset.source_id == source_id,
                    VideoAsset.content_generation < keep_generation,
                    VideoAsset.processing_status.notin_(("STALE", "DELETING")),
                )
            ).all()
        )
        for a in assets:
            a.processing_status = "STALE"
        frames = list(
            session.scalars(
                select(VideoFrame).where(
                    VideoFrame.source_id == source_id,
                    VideoFrame.content_generation < keep_generation,
                    VideoFrame.processing_status.notin_(("STALE", "DELETING")),
                )
            ).all()
        )
        for f in frames:
            f.processing_status = "STALE"
        session.flush()
        return len(assets)

    def delete_for_source(self, session: Session, source_id: str) -> int:
        frames = list(
            session.scalars(select(VideoFrame).where(VideoFrame.source_id == source_id)).all()
        )
        for f in frames:
            session.delete(f)
        assets = list(
            session.scalars(select(VideoAsset).where(VideoAsset.source_id == source_id)).all()
        )
        for a in assets:
            session.delete(a)
        session.flush()
        return len(assets)

    def count_diagnostics(self, session: Session) -> dict[str, int]:
        total_assets = int(session.scalar(select(func.count(VideoAsset.id))) or 0)
        active_assets = int(
            session.scalar(
                select(func.count(VideoAsset.id)).where(
                    VideoAsset.processing_status.notin_(("STALE", "DELETING", "FAILED"))
                )
            )
            or 0
        )
        total_frames = int(session.scalar(select(func.count(VideoFrame.id))) or 0)
        return {
            "total_video_assets": total_assets,
            "active_video_assets": active_assets,
            "total_video_frames": total_frames,
        }
