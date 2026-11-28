"""Repository for Chunk and ChunkContentUnit persistence and retrieval."""

from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.database.models.chunk import Chunk, ChunkContentUnit


class ChunkRepository:
    """Encapsulates SQLAlchemy persistence for Chunk records and unit associations."""

    def get_by_id(self, session: Session, chunk_id: str) -> Chunk | None:
        stmt = (
            select(Chunk)
            .options(selectinload(Chunk.unit_links))
            .where(Chunk.id == chunk_id)
        )
        return session.scalar(stmt)

    def list_by_source(
        self,
        session: Session,
        *,
        source_id: str,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[Chunk], int]:
        base_stmt = (
            select(Chunk)
            .options(selectinload(Chunk.unit_links))
            .where(Chunk.source_id == source_id)
        )
        count_stmt = (
            select(func.count()).select_from(Chunk).where(Chunk.source_id == source_id)
        )
        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                base_stmt.order_by(Chunk.sequence_index.asc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def replace_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        chunks: list[Chunk],
        links: list[ChunkContentUnit],
    ) -> None:
        """Atomically replace all Chunks and unit links for source_id inside a transaction."""
        existing_ids = list(
            session.scalars(select(Chunk.id).where(Chunk.source_id == source_id)).all()
        )
        if existing_ids:
            session.execute(
                delete(ChunkContentUnit).where(ChunkContentUnit.chunk_id.in_(existing_ids))
            )
            session.execute(delete(Chunk).where(Chunk.source_id == source_id))
            session.flush()

        for chunk in chunks:
            session.add(chunk)
        session.flush()
        for link in links:
            session.add(link)
        session.flush()

    def delete_for_source(self, session: Session, source_id: str) -> int:
        res = session.execute(delete(Chunk).where(Chunk.source_id == source_id))
        session.flush()
        return int(res.rowcount or 0)
