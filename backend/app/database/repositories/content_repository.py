"""Repository for ContentUnit persistence and retrieval."""

from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.app.database.models.content_unit import ContentUnit


class ContentRepository:
    """Encapsulates SQLAlchemy persistence for ContentUnit records."""

    def get_by_id(self, session: Session, unit_id: str) -> ContentUnit | None:
        return session.get(ContentUnit, unit_id)

    def list_by_source(
        self,
        session: Session,
        *,
        source_id: str,
        offset: int = 0,
        limit: int = 50,
        unit_type: str | None = None,
    ) -> tuple[list[ContentUnit], int]:
        base_stmt = select(ContentUnit).where(ContentUnit.source_id == source_id)
        count_stmt = (
            select(func.count())
            .select_from(ContentUnit)
            .where(ContentUnit.source_id == source_id)
        )
        if unit_type is not None:
            base_stmt = base_stmt.where(ContentUnit.unit_type == unit_type)
            count_stmt = count_stmt.where(ContentUnit.unit_type == unit_type)

        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                base_stmt.order_by(ContentUnit.sequence_index.asc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def list_all_for_source(self, session: Session, source_id: str) -> list[ContentUnit]:
        stmt = (
            select(ContentUnit)
            .where(ContentUnit.source_id == source_id)
            .order_by(ContentUnit.sequence_index.asc())
        )
        return list(session.scalars(stmt).all())

    def replace_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        units: list[ContentUnit],
    ) -> dict[int, str]:
        """Atomically replace all ContentUnits for source_id inside an active transaction."""
        session.execute(delete(ContentUnit).where(ContentUnit.source_id == source_id))
        session.flush()
        seq_to_id: dict[int, str] = {}
        for unit in units:
            session.add(unit)
        session.flush()
        for unit in units:
            seq_to_id[unit.sequence_index] = unit.id
        return seq_to_id

    def delete_for_source(self, session: Session, source_id: str) -> int:
        res = session.execute(delete(ContentUnit).where(ContentUnit.source_id == source_id))
        session.flush()
        return int(res.rowcount or 0)
