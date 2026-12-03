"""Repository for VisualAsset and VisualVectorReference persistence and invalidation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.visual_asset import (
    VisualAsset,
    VisualAssetOccurrence,
    VisualVectorReference,
)


class VisualAssetRepository:
    """Encapsulates SQLite operations for visual assets and nexus_visual_v1 references."""

    def create(self, session: Session, **kwargs: Any) -> VisualAsset:
        obj = VisualAsset(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def get_by_id(self, session: Session, asset_id: str) -> VisualAsset | None:
        return session.get(VisualAsset, asset_id)

    def list_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int | None = None,
        exclude_stale: bool = True,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[VisualAsset], int]:
        filters = [VisualAsset.source_id == source_id]
        if content_generation is not None:
            filters.append(VisualAsset.content_generation == content_generation)
        if exclude_stale:
            filters.append(VisualAsset.processing_status.notin_(("STALE", "DELETING")))

        total = int(
            session.scalar(select(func.count()).select_from(VisualAsset).where(*filters)) or 0
        )
        stmt = (
            select(VisualAsset)
            .where(*filters)
            .order_by(VisualAsset.created_at.asc(), VisualAsset.id.asc())
            .offset(offset)
            .limit(limit)
        )
        return list(session.scalars(stmt).all()), total

    def list_eligible_for_indexing(
        self, session: Session, *, source_id: str, content_generation: int
    ) -> list[VisualAsset]:
        stmt = (
            select(VisualAsset)
            .where(
                VisualAsset.source_id == source_id,
                VisualAsset.content_generation == content_generation,
                VisualAsset.processing_status.notin_(("STALE", "DELETING", "FAILED")),
            )
            .order_by(VisualAsset.created_at.asc(), VisualAsset.id.asc())
        )
        return list(session.scalars(stmt).all())

    def mark_stale_for_source(
        self, session: Session, *, source_id: str, below_generation: int | None = None
    ) -> int:
        stmt = select(VisualAsset).where(
            VisualAsset.source_id == source_id,
            VisualAsset.processing_status.notin_(("STALE", "DELETING")),
        )
        if below_generation is not None:
            stmt = stmt.where(VisualAsset.content_generation < below_generation)
        rows = list(session.scalars(stmt).all())
        now = datetime.now(UTC)
        for row in rows:
            row.processing_status = "STALE"
            row.updated_at = now
        session.flush()
        return len(rows)

    def create_vector_ref(self, session: Session, **kwargs: Any) -> VisualVectorReference:
        obj = VisualVectorReference(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def list_published_vector_refs_for_source(
        self, session: Session, *, source_id: str
    ) -> list[VisualVectorReference]:
        stmt = select(VisualVectorReference).where(
            VisualVectorReference.source_id == source_id,
            VisualVectorReference.index_status == "PUBLISHED",
        )
        return list(session.scalars(stmt).all())

    def list_all_vector_refs_for_source(
        self, session: Session, *, source_id: str
    ) -> list[VisualVectorReference]:
        stmt = select(VisualVectorReference).where(VisualVectorReference.source_id == source_id)
        return list(session.scalars(stmt).all())

    def mark_vector_refs_stale(
        self,
        session: Session,
        *,
        source_id: str,
        exclude_generation: int | None = None,
    ) -> list[str]:
        stmt = select(VisualVectorReference).where(
            VisualVectorReference.source_id == source_id,
            VisualVectorReference.index_status.in_(("PENDING", "PUBLISHED")),
        )
        if exclude_generation is not None:
            stmt = stmt.where(
                VisualVectorReference.visual_index_generation != exclude_generation
            )
        rows = list(session.scalars(stmt).all())
        point_ids: list[str] = []
        for r in rows:
            r.index_status = "STALE"
            point_ids.append(r.qdrant_point_id)
        session.flush()
        return point_ids

    def get_published_ref_for_point(
        self, session: Session, *, qdrant_point_id: str, collection_name: str
    ) -> VisualVectorReference | None:
        stmt = select(VisualVectorReference).where(
            VisualVectorReference.qdrant_point_id == qdrant_point_id,
            VisualVectorReference.collection_name == collection_name,
            VisualVectorReference.index_status == "PUBLISHED",
        )
        return session.scalars(stmt).first()

    def count_by_status(self, session: Session, *, collection_name: str) -> dict[str, int]:
        rows = session.execute(
            select(VisualVectorReference.index_status, func.count(VisualVectorReference.id))
            .where(VisualVectorReference.collection_name == collection_name)
            .group_by(VisualVectorReference.index_status)
        ).all()
        return {status: int(cnt) for status, cnt in rows}

    def list_vector_refs_for_collection(
        self, session: Session, *, collection_name: str
    ) -> list[VisualVectorReference]:
        stmt = select(VisualVectorReference).where(
            VisualVectorReference.collection_name == collection_name
        )
        return list(session.scalars(stmt).all())

    def delete_vector_refs_by_point_ids(
        self, session: Session, *, collection_name: str, point_ids: list[str]
    ) -> int:
        if not point_ids:
            return 0
        from sqlalchemy import delete

        res = session.execute(
            delete(VisualVectorReference).where(
                VisualVectorReference.collection_name == collection_name,
                VisualVectorReference.qdrant_point_id.in_(point_ids),
            )
        )
        session.flush()
        return int(res.rowcount or 0)

    def create_occurrence(self, session: Session, **kwargs: Any) -> VisualAssetOccurrence:
        obj = VisualAssetOccurrence(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def list_occurrences_for_asset(
        self, session: Session, *, visual_asset_id: str
    ) -> list[VisualAssetOccurrence]:
        stmt = (
            select(VisualAssetOccurrence)
            .where(VisualAssetOccurrence.visual_asset_id == visual_asset_id)
            .order_by(
                VisualAssetOccurrence.page_number.asc(),
                VisualAssetOccurrence.occurrence_index.asc(),
            )
        )
        return list(session.scalars(stmt).all())
