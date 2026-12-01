"""Repository for persistent Conversation Message turns."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.message import Message


class MessageRepository:
    """Encapsulates chronological SQLite persistence for Conversation messages."""

    def get_by_id(self, session: Session, message_id: str) -> Message | None:
        return session.get(Message, message_id)

    def next_sequence_index(self, session: Session, conversation_id: str) -> int:
        max_seq = session.scalar(
            select(func.max(Message.sequence_index)).where(
                Message.conversation_id == conversation_id
            )
        )
        return int(max_seq or 0) + 1

    def create(
        self,
        session: Session,
        *,
        conversation_id: str,
        role: str,
        content: str,
        status: str = "COMPLETED",
        generation_mode: str | None = None,
        provider: str | None = None,
        model_identifier: str | None = None,
        request_id: str | None = None,
    ) -> Message:
        seq = self.next_sequence_index(session, conversation_id)
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            sequence_index=seq,
            status=status,
            generation_mode=generation_mode,
            provider=provider,
            model_identifier=model_identifier,
            request_id=request_id,
        )
        session.add(msg)
        session.flush()
        session.refresh(msg)
        return msg

    def list_paginated(
        self,
        session: Session,
        *,
        conversation_id: str,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[Message], int]:
        base = select(Message).where(Message.conversation_id == conversation_id)
        cnt = (
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == conversation_id)
        )
        total = int(session.scalar(cnt) or 0)
        items = list(
            session.scalars(
                base.order_by(Message.sequence_index.asc()).offset(offset).limit(limit)
            ).all()
        )
        return items, total

    def list_recent_completed(
        self,
        session: Session,
        *,
        conversation_id: str,
        max_turns: int = 6,
    ) -> list[Message]:
        if max_turns <= 0:
            return []
        stmt = (
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.status.in_(("COMPLETED", "ABSTAINED")),
            )
            .order_by(Message.sequence_index.desc())
            .limit(max_turns)
        )
        items = list(session.scalars(stmt).all())
        items.reverse()
        return items

    def update_state(
        self,
        session: Session,
        msg: Message,
        *,
        content: str | None = None,
        status: str | None = None,
        generation_mode: str | None = None,
        provider: str | None = None,
        model_identifier: str | None = None,
    ) -> Message:
        if content is not None:
            msg.content = content
        if status is not None:
            msg.status = status
        if generation_mode is not None:
            msg.generation_mode = generation_mode
        if provider is not None:
            msg.provider = provider
        if model_identifier is not None:
            msg.model_identifier = model_identifier
        msg.updated_at = datetime.now(UTC)
        session.flush()
        return msg
