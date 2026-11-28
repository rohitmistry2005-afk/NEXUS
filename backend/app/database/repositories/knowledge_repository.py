"""Repository for KnowledgeBase persistence operations."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.knowledge_base import KnowledgeBase


class KnowledgeRepository:
    """Encapsulates SQLAlchemy persistence for KnowledgeBase records."""

    def create(
        self,
        session: Session,
        *,
        name: str,
        description: str = "",
        status: str = "ACTIVE",
    ) -> KnowledgeBase:
        kb = KnowledgeBase(name=name, description=description, status=status)
        session.add(kb)
        session.flush()
        session.refresh(kb)
        return kb

    def get_by_id(self, session: Session, kb_id: str) -> KnowledgeBase | None:
        return session.get(KnowledgeBase, kb_id)

    def get_by_name(self, session: Session, name: str) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(func.lower(KnowledgeBase.name) == name.lower())
        return session.scalar(stmt)

    def list_paginated(
        self,
        session: Session,
        *,
        offset: int = 0,
        limit: int = 20,
        status: str | None = None,
    ) -> tuple[list[KnowledgeBase], int]:
        base_stmt = select(KnowledgeBase)
        count_stmt = select(func.count()).select_from(KnowledgeBase)
        if status is not None:
            base_stmt = base_stmt.where(KnowledgeBase.status == status)
            count_stmt = count_stmt.where(KnowledgeBase.status == status)

        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                base_stmt.order_by(KnowledgeBase.created_at.desc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def update(
        self,
        session: Session,
        kb: KnowledgeBase,
        *,
        name: str | None = None,
        description: str | None = None,
        status: str | None = None,
    ) -> KnowledgeBase:
        if name is not None:
            kb.name = name
        if description is not None:
            kb.description = description
        if status is not None:
            kb.status = status
        kb.updated_at = datetime.now(UTC)
        session.flush()
        session.refresh(kb)
        return kb

    def delete(self, session: Session, kb: KnowledgeBase) -> None:
        session.delete(kb)
        session.flush()
