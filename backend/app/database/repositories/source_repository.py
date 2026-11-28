"""Repository for Source metadata persistence operations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.source import Source


class SourceRepository:
    """Encapsulates SQLAlchemy persistence for Source metadata records."""

    def create(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        original_filename: str,
        stored_filename: str,
        relative_storage_path: str,
        media_type: str,
        file_extension: str,
        file_size_bytes: int,
        content_hash: str | None,
        status: str,
        metadata_json: dict[str, Any],
    ) -> Source:
        source = Source(
            knowledge_base_id=knowledge_base_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            relative_storage_path=relative_storage_path,
            media_type=media_type,
            file_extension=file_extension,
            file_size_bytes=file_size_bytes,
            content_hash=content_hash,
            status=status,
            metadata_json=metadata_json,
        )
        session.add(source)
        session.flush()
        session.refresh(source)
        return source

    def get_by_id(self, session: Session, source_id: str) -> Source | None:
        return session.get(Source, source_id)

    def get_by_kb_and_hash(
        self, session: Session, knowledge_base_id: str, content_hash: str
    ) -> Source | None:
        stmt = select(Source).where(
            Source.knowledge_base_id == knowledge_base_id,
            Source.content_hash == content_hash,
        )
        return session.scalar(stmt)

    def list_paginated(
        self,
        session: Session,
        *,
        offset: int = 0,
        limit: int = 20,
        knowledge_base_id: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Source], int]:
        base_stmt = select(Source)
        count_stmt = select(func.count()).select_from(Source)
        if knowledge_base_id is not None:
            base_stmt = base_stmt.where(Source.knowledge_base_id == knowledge_base_id)
            count_stmt = count_stmt.where(Source.knowledge_base_id == knowledge_base_id)
        if status is not None:
            base_stmt = base_stmt.where(Source.status == status)
            count_stmt = count_stmt.where(Source.status == status)

        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                base_stmt.order_by(Source.created_at.desc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def count_by_knowledge_base(self, session: Session, knowledge_base_id: str) -> int:
        stmt = (
            select(func.count())
            .select_from(Source)
            .where(Source.knowledge_base_id == knowledge_base_id)
        )
        return int(session.scalar(stmt) or 0)

    def update_status(
        self,
        session: Session,
        source: Source,
        *,
        status: str,
        error_message: str | None = None,
    ) -> Source:
        source.status = status
        source.error_message = error_message
        source.updated_at = datetime.now(UTC)
        session.flush()
        session.refresh(source)
        return source

    def delete(self, session: Session, source: Source) -> None:
        session.delete(source)
        session.flush()
