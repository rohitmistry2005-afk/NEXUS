"""Repository for Phase 8 AudioAssets, AudioTranscripts, and AudioSegments."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript


class AudioRepository:
    """Encapsulates SQLite operations for Phase 8 audio persistence & segment queries."""

    def create_asset(self, session: Session, **kwargs: Any) -> AudioAsset:
        obj = AudioAsset(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def get_asset(self, session: Session, asset_id: str) -> AudioAsset | None:
        return session.get(AudioAsset, asset_id)

    def get_active_asset_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int | None = None,
    ) -> AudioAsset | None:
        filters = [
            AudioAsset.source_id == source_id,
            AudioAsset.processing_status.notin_(("STALE", "DELETING")),
        ]
        if content_generation is not None:
            filters.append(AudioAsset.content_generation == content_generation)
        stmt = select(AudioAsset).where(*filters).order_by(AudioAsset.created_at.desc()).limit(1)
        return session.scalar(stmt)

    def create_transcript(self, session: Session, **kwargs: Any) -> AudioTranscript:
        obj = AudioTranscript(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def get_active_transcript_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int | None = None,
    ) -> AudioTranscript | None:
        filters = [
            AudioTranscript.source_id == source_id,
            AudioTranscript.status.notin_(("STALE", "DELETING")),
        ]
        if content_generation is not None:
            filters.append(AudioTranscript.content_generation == content_generation)
        stmt = (
            select(AudioTranscript)
            .where(*filters)
            .order_by(AudioTranscript.created_at.desc())
            .limit(1)
        )
        return session.scalar(stmt)

    def get_active_transcript_for_asset(
        self, session: Session, *, audio_asset_id: str
    ) -> AudioTranscript | None:
        stmt = (
            select(AudioTranscript)
            .where(
                AudioTranscript.audio_asset_id == audio_asset_id,
                AudioTranscript.status.notin_(("STALE", "DELETING")),
            )
            .order_by(AudioTranscript.created_at.desc())
            .limit(1)
        )
        return session.scalar(stmt)

    def create_segments_batch(
        self, session: Session, items: list[dict[str, Any]]
    ) -> list[AudioSegment]:
        objs = [AudioSegment(**item) for item in items]
        session.add_all(objs)
        session.flush()
        return objs

    def list_segments_for_asset(
        self,
        session: Session,
        *,
        audio_asset_id: str,
        transcript_id: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[AudioSegment], int]:
        filters = [AudioSegment.audio_asset_id == audio_asset_id]
        if transcript_id is not None:
            filters.append(AudioSegment.transcript_id == transcript_id)
        if start_ms_gte is not None:
            filters.append(AudioSegment.end_ms > start_ms_gte)
        if end_ms_lte is not None:
            filters.append(AudioSegment.start_ms < end_ms_lte)

        total = int(
            session.scalar(select(func.count()).select_from(AudioSegment).where(*filters)) or 0
        )
        stmt = (
            select(AudioSegment)
            .where(*filters)
            .order_by(AudioSegment.segment_index.asc())
            .offset(offset)
            .limit(limit)
        )
        return list(session.scalars(stmt).all()), total

    def mark_stale_for_source(
        self, session: Session, *, source_id: str, below_generation: int | None = None
    ) -> int:
        a_stmt = select(AudioAsset).where(
            AudioAsset.source_id == source_id,
            AudioAsset.processing_status.notin_(("STALE", "DELETING")),
        )
        t_stmt = select(AudioTranscript).where(
            AudioTranscript.source_id == source_id,
            AudioTranscript.status.notin_(("STALE", "DELETING")),
        )
        if below_generation is not None:
            a_stmt = a_stmt.where(AudioAsset.content_generation < below_generation)
            t_stmt = t_stmt.where(AudioTranscript.content_generation < below_generation)

        now = datetime.now(UTC)
        assets = list(session.scalars(a_stmt).all())
        for a in assets:
            a.processing_status = "STALE"
            a.updated_at = now
        for tr in session.scalars(t_stmt).all():
            tr.status = "STALE"
            tr.updated_at = now
        session.flush()
        return len(assets)
