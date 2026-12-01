"""Repository for persistent Conversation CRUD scoped by knowledge_base_id."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.conversation import Conversation


class ConversationRepository:
    """Encapsulates SQLite persistence for Conversation entities."""

    def create(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        title: str = "New Conversation",
        metadata_json: dict | None = None,
    ) -> Conversation:
        conv = Conversation(
            knowledge_base_id=knowledge_base_id,
            title=title.strip() or "New Conversation",
            metadata_json=metadata_json or {},
        )
        session.add(conv)
        session.flush()
        session.refresh(conv)
        return conv

    def get_by_id(self, session: Session, conversation_id: str) -> Conversation | None:
        return session.get(Conversation, conversation_id)

    def list_paginated(
        self,
        session: Session,
        *,
        offset: int = 0,
        limit: int = 20,
        knowledge_base_id: str | None = None,
    ) -> tuple[list[Conversation], int]:
        stmt = select(Conversation)
        count_stmt = select(func.count()).select_from(Conversation)
        if knowledge_base_id is not None:
            stmt = stmt.where(Conversation.knowledge_base_id == knowledge_base_id)
            count_stmt = count_stmt.where(Conversation.knowledge_base_id == knowledge_base_id)
        total = int(session.scalar(count_stmt) or 0)
        items = list(
            session.scalars(
                stmt.order_by(Conversation.updated_at.desc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def update(
        self,
        session: Session,
        conv: Conversation,
        *,
        title: str | None = None,
        status: str | None = None,
    ) -> Conversation:
        if title is not None:
            conv.title = title.strip() or conv.title
        if status is not None:
            conv.status = status
        conv.updated_at = datetime.now(UTC)
        session.flush()
        session.refresh(conv)
        return conv

    def delete(self, session: Session, conv: Conversation) -> None:
        session.delete(conv)
        session.flush()
